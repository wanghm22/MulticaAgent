"""Fixed, shared correctness cases. No candidate code is changed here."""
import traceback


def run_checks(op, g, torch):
    torch.manual_seed(20270103)
    torch.cuda.manual_seed_all(20270103)
    f = g['my_' + op]
    module = g.get({'conv2d': 'conv_module'}.get(op, op + '_module'))
    cases = []

    def rand(shape, dtype=torch.float16):
        return torch.empty(shape, device='cuda', dtype=dtype).uniform_(-1, 1)

    def check(name, fun):
        try:
            metrics = fun()
            torch.cuda.synchronize()
            cases.append(dict(name=name, status='passed', metrics=metrics))
        except Exception as exc:
            cases.append(dict(name=name, status='failed', error=str(exc), traceback=traceback.format_exc()))
            traceback.print_exc()
        print('SMOKE', cases[-1], flush=True)

    def compare(y, ref, dtype, kind=op):
        assert isinstance(y, torch.Tensor), 'output must be tensor'
        assert y.shape == ref.shape, f'shape {y.shape} != {ref.shape}'
        assert y.dtype == dtype, f'dtype {y.dtype} != {dtype}'
        assert y.device.type == 'cuda', 'output device changed'
        a, b = y.cpu().float(), ref.cpu().float()
        err = (a-b).abs()
        absolute = err.max().item() if err.numel() else 0
        relative = (err / b.abs().clamp_min(1e-3 if kind != 'abs' else 1e-6)).max().item() if err.numel() else 0
        if kind == 'abs':
            assert absolute < 1e-5 and relative < 1e-4, (absolute, relative)
        elif kind == 'aminmax':
            assert absolute < 1e-2, absolute
        elif kind == 'conv2d':
            assert (err <= 1e-2 + 1e-2*b.abs()).all().item(), f'{(err > 1e-2+1e-2*b.abs()).sum().item()} violations'
        elif kind in ['mm', 'mv']:
            assert absolute < (1e-2 if kind == 'mm' else 1) and relative < 1e-2, (absolute, relative)
        elif kind == 'softmax':
            assert absolute < 1e-2, absolute
            assert (a >= 0).all().item(), 'negative probability'
        return dict(max_abs_err=absolute, max_rel_err=relative, dtype=str(dtype), shape=list(y.shape))

    if op == 'abs':
        def one(x, inplace=False):
            before = x.clone()
            y = module.abs_(x) if inplace else f(x)
            metrics = compare(y, before.abs(), x.dtype)
            assert torch.equal(x, before.abs() if inplace else before), 'input mutation contract'
            if inplace: assert y.data_ptr() == x.data_ptr(), 'abs_ did not return input storage'
            return metrics
        check('target_seed_20270103', lambda: one(rand((1024,1024),torch.float32)))
        check('small_fp16', lambda: one(rand((7,33))))
        check('small_fp32_noncontiguous', lambda: one(rand((11,7),torch.float32).t()))
        check('small_int64', lambda: one(torch.arange(-33,32,device='cuda')))
        check('inplace_fp32', lambda: one(rand((7,33),torch.float32),True))
    elif op == 'aminmax':
        def one(x, dim=1, keepdim=False, out=False):
            cpu = x.cpu().float()
            refs = torch.aminmax(cpu, dim=dim, keepdim=keepdim)
            kwargs = dict(dim=dim, keepdim=keepdim)
            outputs = None
            if out:
                outputs = tuple(torch.empty(r.shape,dtype=x.dtype,device='cuda') for r in refs)
                kwargs['out'] = outputs
            ys = f(x, **kwargs)
            assert len(ys) == 2
            metrics = [compare(y,r,x.dtype) for y,r in zip(ys,refs)]
            if out:
                assert all(y.data_ptr()==o.data_ptr() for y,o in zip(ys,outputs)), 'out storage mismatch'
            return metrics
        check('target_seed_20270103', lambda: one(rand((4096,256))))
        check('small_keepdim', lambda: one(rand((7,33)),keepdim=True))
        check('small_dim0_fp32', lambda: one(rand((7,33),torch.float32),dim=0))
        check('small_global', lambda: one(rand((7,33)),dim=None))
        check('small_out', lambda: one(rand((7,33)),out=True))
    elif op == 'conv2d':
        def one(x,w,b,stride=1,padding=1):
            ref = torch.conv2d(x.cpu().float(),w.cpu().float(),None if b is None else b.cpu().float(),stride,padding)
            return compare(f(x,w,b,stride,padding,1,1),ref,x.dtype)
        check('target_seed_20270103', lambda: one(rand((2,64,32,32)),rand((64,64,3,3)),rand((64,))*.1))
        check('small_fp16', lambda: one(rand((1,8,7,9)),rand((12,8,3,3)),rand((12,))*.1))
        check('small_no_bias_fp32', lambda: one(rand((1,8,5,7),torch.float32),rand((8,8,3,3),torch.float32),None))
    elif op in ['mm','mv']:
        def one(a,b,out=False):
            ref = (torch.mm if op=='mm' else torch.mv)(a.cpu().float(),b.cpu().float())
            if out:
                output = torch.empty(ref.shape,device='cuda',dtype=a.dtype)
                y = module.mm_out(a,b,out=output)
                assert y.data_ptr() == output.data_ptr(), 'out storage mismatch'
            else: y=f(a,b)
            return compare(y,ref,a.dtype)
        ashape,bshape = ((15,160),(160,1024)) if op=='mm' else ((160,1024),(1024,))
        check('target_seed_20270103', lambda: one(rand(ashape),rand(bshape)))
        ashape,bshape = ((7,33),(33,17)) if op=='mm' else ((7,33),(33,))
        check('small_fp16', lambda: one(rand(ashape),rand(bshape)))
        check('small_fp32', lambda: one(rand(ashape,torch.float32),rand(bshape,torch.float32)))
        if op=='mm': check('small_out', lambda: one(rand(ashape),rand(bshape),out=True))
    elif op == 'softmax':
        def one(x,dim=-1,half=False,out=False):
            ref=torch.softmax(x.cpu().float(),dim)
            dtype=torch.float32 if half else x.dtype
            if out:
                output=torch.empty_like(x,dtype=dtype)
                y=module.softmax_out(x,dim,half,out=output)
                assert y.data_ptr()==output.data_ptr(), 'out storage mismatch'
            else: y=f(x,dim,half) if half else f(x,dim)
            metrics=compare(y,ref,dtype)
            sum_err=(y.cpu().float().sum(dim)-1).abs().max().item()
            assert sum_err < 1e-2, sum_err
            metrics['sum_err']=sum_err
            return metrics
        check('target_seed_20270103',lambda: one(rand((1024,1024))))
        check('small_fp16',lambda: one(rand((7,33))))
        check('small_dim0_fp32',lambda: one(rand((7,33),torch.float32),0))
        check('small_half_to_float',lambda: one(rand((7,33)),half=True))
        check('small_out',lambda: one(rand((7,33)),out=True))
    elif op == 'topk':
        def one(x,k=10,dim=-1,largest=True,sorted_flag=True):
            before=x.cpu().clone()
            ref=torch.topk(before.float(),k,dim=dim,largest=largest,sorted=sorted_flag).values
            v,i=f(x,k,dim,largest,sorted_flag)
            torch.testing.assert_close(x.cpu(),before,rtol=0,atol=0,equal_nan=True,msg='topk mutated input')
            assert v.dtype==x.dtype and i.dtype==torch.int64, 'dtype mismatch'
            assert v.device==x.device and i.device==x.device, 'device mismatch'
            v,i=v.cpu().float(),i.cpu()
            assert v.shape==ref.shape and i.shape==ref.shape, 'shape mismatch'
            assert ((i>=0)&(i<x.shape[dim])).all().item(), 'index out of range'
            si=i.sort(dim=dim).values
            assert (si.diff(dim=dim)!=0).all().item(), 'duplicate topk indices'
            gathered=x.cpu().float().gather(dim,i)
            # Selection and gather are exact for supplied finite inputs; tie order is free.
            torch.testing.assert_close(gathered,v,rtol=0,atol=0,equal_nan=True,msg='gather mismatch')
            torch.testing.assert_close(v.sort(dim=dim).values,ref.sort(dim=dim).values,rtol=0,atol=0,equal_nan=True,msg='selected value multiset mismatch')
            if sorted_flag: torch.testing.assert_close(v,v.sort(dim=dim,descending=largest).values,rtol=0,atol=0,equal_nan=True,msg='ordering mismatch')
            return dict(unique_indices=True,exact_gather=True,exact_selected_values=True,shape=list(v.shape),dtype=str(x.dtype))
        check('frozen_target_unique_gather',lambda: one(g['x']))
        check('target_seed_20270103',lambda: one(rand((1048576,))))
        check('target_all_zero',lambda: one(torch.zeros(1048576,device='cuda',dtype=torch.float16)))
        check('target_repeated_values',lambda: one((torch.arange(1048576,device='cuda')%17).to(torch.float16)-8))
        check('target_all_negative',lambda: one(-rand((1048576,)).abs()-.125))
        def sparse():
            x=torch.zeros(1048576,device='cuda',dtype=torch.float16)
            ix=torch.tensor([3,900,4097,8001,16385,65535,131073,524289,800003,1048575],device='cuda')
            x[ix]=torch.arange(1,11,device='cuda',dtype=torch.float16)
            return one(x)
        check('target_ten_distinct_positive_rest_zero',sparse)
        def specials():
            x=rand((1048576,))
            x[:8]=torch.tensor([float('nan'),float('inf'),-float('inf'),0.,-0.,float('nan'),float('inf'),-float('inf')],device='cuda',dtype=x.dtype)
            return one(x)
        check('target_nan_inf_signed_zero',specials)
        check('target_all_negative_inf',lambda: one(torch.full((1048576,),-float('inf'),device='cuda',dtype=torch.float16)))
        check('small_batched_fp32',lambda: one(rand((3,37),torch.float32),7))
        check('small_smallest_unsorted',lambda: one(rand((3,37)),7,largest=False,sorted_flag=False))
        check('small_k_zero',lambda: one(rand((3,37)),0))
    return dict(status='passed' if all(c['status']=='passed' for c in cases) else 'failed',
                seed=20270103, cases=cases, precision='original benchmark tolerances; topk exact semantic checks')
