import unittest
import numpy as np
import torch
from f7vt25v5.libero_scene_metric.manifold import Product,Euclidean,pack,unpack,so3,from_eef10,to_eef10
from f7vt25v5.libero_scene_metric.mapping import HistoryMapping,sample_history_state
from f7vt25v5.libero_scene_metric.paths import DiscretePath,NetworkPath,reparameterize
from f7vt25v5.libero_scene_metric.metric import SceneMetric,barrier
from f7vt25v5.libero_scene_metric.geometry import SphereScene,primitive_sdf
from f7vt25v5.libero_scene_metric.solver import solve,optimize
from openwam.model.action_flow import rfmp
from openwam.model.action_flow.sources import CommandRangeHistorySource
from l2_mapping import A2AScale,integrate_batch
from l2_calibrate import DEFAULT_STATS


def state(b=3,h=8):
    p=torch.randn(b,h,3,dtype=torch.double)*.2
    r=so3.exp(torch.randn(b,h,3,dtype=torch.double)*.3)
    return pack(p,r,torch.randn(b,h,1,dtype=torch.double))


def metric(b=3, beta=4.):
    scale=A2AScale(DEFAULT_STATS)
    mp=HistoryMapping.from_scale(scale,torch.zeros(b,3,dtype=torch.double),torch.eye(3,dtype=torch.double).repeat(b,1,1))
    scene=SphereScene(torch.tensor([[[.3,0,0]]],dtype=torch.double).repeat(b,1,1),
        torch.eye(3,dtype=torch.double)[None,None].repeat(b,1,1,1),torch.ones(b,1,3,dtype=torch.double)*.01,
        torch.full((b,1),2),torch.zeros(b,1,3,dtype=torch.double),torch.ones(b,1,dtype=torch.double)*.01,
        torch.ones(b,1,1,dtype=torch.bool),torch.zeros(b,1,dtype=torch.long),1)
    return SceneMetric(mp,scene,beta=beta)


class Core(unittest.TestCase):
    def setUp(self):torch.manual_seed(830)
    def test_so3_exp_log_and_metric(self):
        x,y=state(),state();v=Product.log(x,y)
        torch.testing.assert_close(Product.exp(x,v),y,atol=1e-13,rtol=1e-13)
        p,r,g=unpack(x);wv=so3.matrix_to_rot6d(r@so3.hat(v[...,3:6]))
        velocity=torch.cat((v[...,:3],wv,v[...,6:]),-1)
        loss=rfmp.flow_loss(velocity,r,torch.zeros_like(p),torch.zeros_like(p),torch.zeros_like(g),torch.ones(3,8,10))
        torch.testing.assert_close(loss,Product.norm2(v).mean(),atol=1e-13,rtol=1e-13)
        for angle in (0.,1e-9,3.141592-1e-6):
            w=torch.tensor([[angle,0.,0.]],dtype=torch.double)
            torch.testing.assert_close(so3.log(so3.exp(w)),w,atol=1e-11,rtol=1e-11)
    def test_warm_initialization_retains_new_endpoints(self):
        from f7vt25v5.libero_scene_metric.paths import warm_start
        from f7vt25v5.libero_scene_metric.manifold import interpolate
        x,y=state(2),state(2);t=torch.linspace(0,1,5,dtype=torch.double)
        line=interpolate(Product(),x[:,None],y[:,None],t[None,:,None,None]);points,velocity,_=reparameterize(line,Product())
        new=state(2);guess=warm_start(DiscretePath(points,velocity),new,y,9)
        self.assertTrue(torch.equal(guess[:,0],new));self.assertTrue(torch.equal(guess[:,-1],y))
        pp,_,_=solve(metric(2),new,y,knots=9,max_iterations=2,initial_path=guess,check_skip=False,diagnostics=False)
        self.assertTrue(torch.equal(pp[:,0],new));self.assertTrue(torch.equal(pp[:,-1],y))
    def test_decoder_l2(self):
        scale=A2AScale(DEFAULT_STATS);m=metric().mapping;x=state();p,r,_=unpack(x)
        z=np.concatenate((p.numpy(),2*(so3.log(r).numpy()-scale.act_low[3:])/scale.act_span[3:]-1),-1)
        np.testing.assert_allclose(m.increments(x[:,None])[:,0],scale.decode_normalized(z),atol=1e-14)
        p,r=m.poses(x[:,None],3);pp,rr=integrate_batch(scale.decode_normalized(z),m.position.numpy(),m.rotation.numpy())
        np.testing.assert_allclose(p[:,0,:,-1],pp,atol=1e-13);np.testing.assert_allclose(r[:,0,:,-1],rr,atol=1e-13)
    def test_noise_is_upstream_bitwise(self):
        scale=A2AScale(DEFAULT_STATS);h=to_eef10(state()).float()
        source=CommandRangeHistorySource(noise_var=.25,history_weight=1.,noise_dims=[9]);source.configure(scale.raw['command_rotvec'])
        torch.manual_seed(44);ref=source.sample_state(h,h)
        actual=sample_history_state(h,scale.raw['command_rotvec'],44)
        for a,b in zip(ref,actual):self.assertTrue(torch.equal(a,b))
        for a,b in zip(actual,sample_history_state(h,scale.raw['command_rotvec'],44)):self.assertTrue(torch.equal(a,b))
    def test_barrier_and_sdf_gradients(self):
        for kind in (0,2,3,5,6):
            p=torch.tensor([[.041,.02,.013]],dtype=torch.double,requires_grad=True)
            size=torch.tensor([[.02,.03,.01]],dtype=torch.double);k=torch.tensor([kind])
            d,n=primitive_sdf(p,size,k);auto=torch.autograd.grad(d.sum(),p)[0]
            torch.testing.assert_close(auto,n,atol=1e-12,rtol=1e-12)
        m=metric();m.scene.centers[:]=torch.tensor([.025,.02,.005])
        x=state();v=torch.randn(3,1,8,7,dtype=torch.double)*.02
        zero=torch.zeros_like(v,requires_grad=True)
        f=lambda q:m.penalty(Product.exp(x[:,None],q)).sum()
        grad=torch.autograd.grad(f(zero),zero)[0]
        self.assertGreater(float(grad.abs().max()),0)
        finite=(f(1e-5*v)-f(-1e-5*v))/(2e-5)
        torch.testing.assert_close((grad*v).sum(),finite,atol=1e-7,rtol=1e-5)
    def test_beta_zero_and_skip(self):
        x,y=state(),state();m=metric(beta=0.)
        points,v,info=solve(m,x,y,knots=9,diagnostics=False)
        self.assertTrue(torch.equal(points[:,0],x));self.assertTrue(torch.equal(points[:,-1],y))
        self.assertTrue(info['skipped'].all());self.assertTrue((info['iterations']==0).all())
        self.assertTrue(torch.equal(v[:,0],Product.log(x,y)))
        far=metric(beta=8.);far.scene.centers[:]=100.
        self.assertTrue(far.straight_skip(x,y,knots=5,subdivisions=4)[0].all())
        p2,v2,_=solve(far,x,y,knots=9,diagnostics=False,subdivisions=4)
        self.assertTrue(torch.equal(points,p2));self.assertTrue(torch.equal(v,v2))
    def test_network_endpoints_and_bitwise_rfmp(self):
        x,y=state(),state();target=to_eef10(y).float();p,r,g=unpack(x);start=(p.float(),r,g.float())
        points,v,info=solve(metric(beta=0.),x,y,knots=9,diagnostics=False)
        path=NetworkPath(DiscretePath(points,v),start,target,info['skipped'])
        ids=torch.arange(3);t=torch.tensor([.15,.4,.83])
        actual,vel=path.sample(ids,t);ref,_,vp,ww,vg=rfmp.training_path_from_state(start,target,t)
        self.assertTrue(torch.equal(actual,ref));self.assertTrue(torch.equal(vel,torch.cat((vp.double(),ww,vg.double()),-1)))
        self.assertTrue(torch.equal(path.sample(ids,torch.zeros(3))[0],rfmp.pack(*start)))
        self.assertTrue(torch.equal(path.sample(ids,torch.ones(3))[0],target))
        self.assertTrue(torch.equal(path.sample_state(ids,torch.ones(3))[0],from_eef10(target)))
    def test_composed_rotation_derivative(self):
        x,y=state(),state();t=torch.linspace(0,1,9,dtype=torch.double)
        points=Product.exp(x[:,None],t[None,:,None,None]*Product.log(x,y)[:,None])
        bend=torch.randn(3,9,8,7,dtype=torch.double)*.1*torch.sin(torch.pi*t)[None,:,None,None]
        points=Product.exp(points,bend);points[:,0]=x;points[:,-1]=y
        points,v,_=reparameterize(points,Product())
        p,r,g=unpack(x);target=to_eef10(state()).float()
        path=NetworkPath(DiscretePath(points,v),(p.float(),r,g.float()),target,torch.zeros(3,dtype=torch.bool))
        ids=torch.arange(3);s=torch.tensor([.17,.43,.81],dtype=torch.double);eps=1e-6
        xx,vv=path.sample_state(ids,s);lo,_=path.sample_state(ids,s-eps);hi,_=path.sample_state(ids,s+eps)
        fd=Product.log(lo,hi)/(2*eps)
        torch.testing.assert_close(fd,vv,atol=5e-6,rtol=5e-6)
        pp,rr,gg=unpack(xx)
        torch.testing.assert_close(rr.transpose(-1,-2)@rr,torch.eye(3,dtype=torch.double).expand_as(rr),atol=1e-12,rtol=1e-12)
    def test_zero_length_and_fixed_endpoints(self):
        x=state();pts=x[:,None].repeat(1,9,1,1);out,v,l=reparameterize(pts,Product())
        self.assertTrue(torch.isfinite(v).all());self.assertTrue(torch.equal(out[:,0],x))
        torch.testing.assert_close(v,torch.zeros_like(v),atol=1e-12,rtol=0)
    def test_penalty_gradient_and_shared_geometry(self):
        x=state();m=metric();v=torch.randn(3,8,7,dtype=torch.double)
        expected=(1+m.beta*m.penalty(x))*Product.norm2(v)
        torch.testing.assert_close(expected,m.quadratic(x,v))
    def test_tiled_sdf_against_direct_autograd(self):
        from f7vt25v5.libero_scene_metric.geometry import _BallDistances
        b,q,h,u,n,j=2,3,2,3,4,7
        points=torch.randn(b,q,h,u,n,3,dtype=torch.double,requires_grad=True)*.1
        centers=torch.randn(b,j,3,dtype=torch.double)*.1
        rotations=so3.exp(torch.randn(b,j,3,dtype=torch.double)*.3)
        sizes=torch.ones(b,j,3,dtype=torch.double)*.03
        kinds=torch.tensor([[0,2,3,5,6,6,2]]).repeat(b,1)
        radii=torch.ones(b,n,dtype=torch.double)*.01
        allowed=torch.rand(b,n,j)>.25;allowed[:,0,:]=True
        actual=_BallDistances.apply(points,centers,rotations,sizes,kinds,radii,allowed)
        expected=[]
        for k in range(j):
            local=torch.einsum('bqhusd,bdc->bqhusc',points-centers[:,None,None,None,None,k],rotations[:,k])
            d,_=primitive_sdf(local,sizes[:,None,None,None,None,k],kinds[:,None,None,None,None,k])
            d=d-radii[:,None,None,None,:]
            d=torch.where(allowed[:,None,None,None,:,k],d,torch.inf)
            expected.append(d.flatten(-2).min(-1).values)
        expected=torch.stack(expected,-1)
        torch.testing.assert_close(actual,expected,atol=1e-13,rtol=1e-13)
        a=torch.autograd.grad(actual.sum(),points,retain_graph=True)[0]
        e=torch.autograd.grad(expected.sum(),points)[0]
        torch.testing.assert_close(a,e,atol=1e-12,rtol=1e-12)
    def test_grid_lower_bound_and_gradient(self):
        from grid_cache import GridCache
        raw=dict(centers=np.array([[0.,0.,0.],[.04,.01,0.]]),rotations=np.tile(np.eye(3),(2,1,1)),
            sizes=np.ones((2,3))*.02,kinds=np.array([6,2]),groups=np.array([0,0]),group_count=1,
            balls=np.array([[0.,0.,0.]]),radii=np.array([.003]),allowed=np.ones((1,2),bool))
        grid=GridCache(cell=.01).scene([raw],'cpu')
        p=torch.tensor([[[[[-.032,.002,.003]],[[.12,.032,.001]],[[.012,.002,.003]]]]],dtype=torch.double,requires_grad=True)
        r=torch.eye(3,dtype=torch.double).expand(*p.shape[:-1],3,3)
        d=grid.distances(p,r)
        exact=[]
        for c,size,kind in zip(raw['centers'],raw['sizes'],raw['kinds']):
            dd,_=primitive_sdf(p-torch.tensor(c),torch.tensor(size),torch.tensor(kind));exact.append(dd)
        ref=torch.stack(exact,-1).amin((-1,-2))-.003
        self.assertTrue((d[...,0]<=ref+1e-10).all())
        g=torch.autograd.grad(d.sum(),p)[0]
        v=torch.randn_like(p);eps=1e-7
        fd=(grid.distances(p+eps*v,r).sum()-grid.distances(p-eps*v,r).sum())/(2*eps)
        torch.testing.assert_close((g*v).sum(),fd,atol=1e-7,rtol=1e-7)
        # Off-origin surface points exercise rotation as well as translation.
        grid.balls=torch.tensor([[[.005,-.003,.002],[.001,.008,.002]]],dtype=torch.double)
        grid.radii=torch.tensor([[.002,.003]],dtype=torch.double);grid.allowed=torch.ones((1,2,1),dtype=torch.bool)
        pp=(p.detach()+.000321).requires_grad_();rr=r.clone().requires_grad_()
        actual=grid.distances(pp,rr);reference=grid.distances_autograd(pp,rr)
        torch.testing.assert_close(actual,reference,atol=1e-14,rtol=1e-14)
        ga=torch.autograd.grad(actual.sum(),(pp,rr),retain_graph=True)
        gr=torch.autograd.grad(reference.sum(),(pp,rr))
        for x,y in zip(ga,gr):torch.testing.assert_close(x,y,atol=1e-12,rtol=1e-12)
    def test_large_batch_beta_zero(self):
        from f7vt25v5.libero_scene_metric.solver import solve_many
        x,y=state(2048),state(2048)
        p,v,info=solve_many(metric(2048,beta=0.),x,y,batch_size=128,knots=5,diagnostics=False)
        self.assertEqual(len(p),2048)
        self.assertTrue(torch.equal(p[:,0],x));self.assertTrue(torch.equal(p[:,-1],y))
        self.assertTrue(info['skipped'].all());self.assertTrue(info['converged'].all())
    def test_encoding_refs(self):
        from encoding import encode_motion
        from openwam.model.action_flow.history import materialize_history_stats
        from openwam.dataloader.transforms.rotation import convert_rotation,RotationType
        scale=A2AScale(DEFAULT_STATS);past=np.random.default_rng(5).normal(size=(8,6))*.003
        _,z=scale.history_center(past)
        encoded=encode_motion(scale,past,np.zeros(8))
        np.testing.assert_array_equal(encoded[:,:3],z[:,:3])
        c=materialize_history_stats(scale.raw,'min-max',history_rotation_scale='command_range')['command_rotvec']
        w=c['min']+.5*(z[:,3:]+1)*(c['max']-c['min'])
        np.testing.assert_array_equal(encoded[:,3:9],convert_rotation(w,RotationType.AXIS_ANGLE,RotationType.ROTATION_6D).astype(np.float32))
    def test_l3_restored_adapter_and_tail_mask(self):
        import tempfile,json
        from pathlib import Path
        from l3_adapter import WindowSceneIndex,load_restored_window
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);(root/'meta').mkdir();n=20
            p=np.arange(n)[:,None]*np.array([[.001,0,0]])
            r=np.tile(np.eye(3),(n,1,1));eef=np.c_[np.zeros((n,3)),r[:,:,:2].transpose(0,2,1).reshape(n,6),np.ones(n)]
            np.savez(root/'s.npz',sim_state=np.zeros((n,10)),eef_position=p,eef_rotation=r,
                recorded_eef_position=np.r_[p,p[-1:]]+.1,recorded_eef_rotation=np.tile(np.eye(3),(n+1,1,1)),
                gripper_qpos=np.tile([.04,-.04],(n,1)),object_position_quaternion_wxyz=np.zeros((n,1,7)),
                object_names=np.array(['bowl']),held_mask=np.zeros((n,1),bool),observation_frame=np.arange(n),
                action_frame=np.arange(n)+1,sim_state_frame=np.arange(n)+1,action=eef)
            (root/'meta/scene_index.json').write_text(json.dumps(dict(complete=True,episodes=[dict(episode_index=0,length=n,sidecar='s.npz',model_xml='unused.xml')])) )
            (root/'meta/info.json').write_text(json.dumps(dict(splits=dict(train='0:1'))))
            index=WindowSceneIndex(root,val_ratio=0);scale=A2AScale(DEFAULT_STATS)
            row=load_restored_window(index,7,scale,require_full_future=True)
            np.testing.assert_allclose(row['physical_future'][:,:3],np.tile([.001,0,0],(8,1)),atol=1e-14)
            np.testing.assert_allclose(row['p0'],p[7],atol=0)
            tail=load_restored_window(index,18,scale)
            np.testing.assert_array_equal(tail['future_valid'],[1,0,0,0,0,0,0,0])
            np.testing.assert_array_equal(tail['physical_future'][1:],np.zeros((7,6)))
            with self.assertRaises(ValueError):load_restored_window(index,18,scale,require_full_future=True)
