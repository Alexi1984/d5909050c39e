"""Independent CPU collision-hull SDF checks, including MuJoCo's mesh frame."""
import bootstrap
import itertools
import unittest
import numpy as np
import mujoco
from mesh_sdf import distance
from surface import mesh_vertices,samples
from common import OUT,write_json


class GeometryTests(unittest.TestCase):
    def test_union_broadphase_grid_values(self):
        from collision_cache import make_asset,primitive
        vertices=np.asarray(list(itertools.product((-.02,.02),repeat=3)))
        parts=[dict(center=np.zeros(3),rotation=np.eye(3),size=np.ones(3)*.02,kind=7,vertices=vertices),
            dict(center=np.array([.05,.01,0.]),rotation=np.eye(3),size=np.array([.013,0,0]),kind=2,vertices=np.empty((0,3)))]
        asset=make_asset(parts,.01);values=asset['values'].transpose(2,1,0)
        axes=[np.linspace(a,b,n) for a,b,n in zip(asset['low'],asset['high'],values.shape)]
        points=np.stack(np.meshgrid(*axes,indexing='ij'),-1).reshape(-1,3)
        reference=np.minimum(distance(points,vertices),primitive(points-parts[1]['center'],parts[1]['size'],2))
        np.testing.assert_allclose(values.ravel(),reference,atol=2e-12,rtol=0)

    def test_hull_matches_analytic_box(self):
        vertices=np.asarray(list(itertools.product((-1.,1.),repeat=3)))*np.array([.04,.06,.03])
        points=np.random.default_rng(918).uniform(-.1,.1,(2000,3));q=abs(points)-np.array([.04,.06,.03])
        reference=np.linalg.norm(np.maximum(q,0),axis=-1)+np.minimum(q.max(-1),0)
        np.testing.assert_allclose(distance(points,vertices),reference,atol=2e-12,rtol=0)

    def test_rotated_compiled_mesh_against_mujoco(self):
        vertices=np.array([[.01,.02,.06],[-.05,-.04,-.02],[.04,-.03,-.03],[.02,.07,-.01]])
        model=mujoco.MjModel.from_xml_string('<mujoco><asset><mesh name="shape" vertex="'+' '.join(map(str,vertices.ravel()))+'"/></asset><worldbody><geom name="shape" type="mesh" mesh="shape" pos=".12 -.04 .2" euler=".4 -.2 .7"/><geom name="point" type="sphere" size=".000001" pos="1 1 1"/></worldbody></mujoco>')
        data=mujoco.MjData(model);mujoco.mj_forward(model,data);gid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'shape');pid=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_GEOM,'point')
        local=mesh_vertices(model,gid);points=np.random.default_rng(17).uniform(-.09,.09,(500,3));world=points@data.geom_xmat[gid].reshape(3,3).T+data.geom_xpos[gid]
        approx=distance(points,local);exact=[]
        for point in world:
            data.geom_xpos[pid]=point;exact.append(mujoco.mj_geomDistance(model,data,gid,pid,10,None)+1e-6)
        error=np.abs(approx-exact);write_json(OUT/'mesh_oracle.json',dict(n=len(points),maximum=float(error.max()),p95=float(np.quantile(error,.95)),near_count=int(np.sum(np.asarray(exact)<.03))))
        self.assertLess(float(error.max()),1e-5)
        for mm in (25,12,8):
            pp,rr=samples(7,(0.,0.,0.),local.tobytes(),mm/1000)
            self.assertLess(float(np.max(abs(distance(pp,local)))),1e-8)
            self.assertTrue(np.all(rr==.001))


if __name__=='__main__':unittest.main()
