"""Toy-style g arc-length resampling and Hermite labels, extended to SO(3)."""
import torch
from .manifold import Product, interpolate


class DiscretePath:
    def __init__(self, points, velocities, space=None):
        self.points, self.velocities = points, velocities
        self.space = space or Product()
        if points.ndim != 4 or points.shape[:3] != velocities.shape[:3]:
            raise ValueError('Expected [B,K,H,D] states and tangents')

    def sample(self, indices, s):
        indices = torch.as_tensor(indices, device=self.points.device, dtype=torch.long)
        s = torch.as_tensor(s, device=self.points.device, dtype=self.points.dtype)
        if indices.shape != s.shape or torch.any((s<0)|(s>1)):
            raise ValueError('Matching indices and s in [0,1] required')
        n = self.points.shape[1]-1
        left = (s*n).long().clamp(0,n-1)
        u = (s*n-left)[...,None,None]
        x, v = self.space.hermite(self.points[indices,left], self.points[indices,left+1],
             self.velocities[indices,left],self.velocities[indices,left+1],u,1/n)
        x = torch.where((s==0)[...,None,None],self.points[indices,0],x)
        x = torch.where((s==1)[...,None,None],self.points[indices,-1],x)
        return x,v

    def grid(self, subdivisions=16):
        times = torch.linspace(0,1,(self.points.shape[1]-1)*subdivisions+1,device=self.points.device,dtype=self.points.dtype)
        ids = torch.arange(len(self.points),device=times.device).repeat_interleave(len(times))
        x,v = self.sample(ids,times.repeat(len(self.points)))
        return x.reshape(len(self.points),len(times),*x.shape[-2:]),v.reshape(len(self.points),len(times),*v.shape[-2:])


def reparameterize(points, space):
    b,k,h,_ = points.shape
    d = space.log(points[:,:-1],points[:,1:])
    lengths = space.norm2(d).clamp_min(0).sqrt()
    arc = torch.cat((torch.zeros_like(lengths[:,:1]),lengths.cumsum(1)),1)
    total = arc[:,-1]
    targets = total[:,None]*torch.linspace(0,1,k,device=points.device,dtype=points.dtype)
    left = (torch.searchsorted(arc.contiguous(),targets.contiguous(),right=True)-1).clamp(0,k-2)
    rows = torch.arange(b,device=points.device)[:,None]
    u = (targets-arc[rows,left])/lengths[rows,left].clamp_min(1e-14)
    out = interpolate(space,points[rows,left],points[rows,left+1],u[...,None,None])
    out[:,0],out[:,-1] = points[:,0],points[:,-1]
    tangents = space.log(out,torch.cat((out[:,1:],out[:,-1:]),1))-space.log(out,torch.cat((out[:,:1],out[:,:-1]),1))
    norm = space.norm2(tangents).clamp_min(0).sqrt()
    velocity = tangents*(total[:,None]/norm.clamp_min(1e-14))[...,None,None]
    return out,velocity,total


def arc_velocity(points, space=None):
    """Velocities of a path whose knots are uniform in g arc length: the tangents of `reparameterize`, recomputed from its output.

    points [B,K,H,13]; returns ([B,K,H,7] with |velocity|_g equal to the polyline length of `points`, the length [B]).
    """
    space = space or Product()
    total = space.norm2(space.log(points[:, :-1], points[:, 1:])).clamp_min(0).sqrt().sum(1)
    tangents = (space.log(points, torch.cat((points[:, 1:], points[:, -1:]), 1))
                - space.log(points, torch.cat((points[:, :1], points[:, :-1]), 1)))
    norm = space.norm2(tangents).clamp_min(0).sqrt()
    return tangents * (total[:, None] / norm.clamp_min(1e-14))[..., None, None], total


def displaced_training_path(state, target, t, points, active):
    """The quantities of rfmp.training_path_from_state, displaced by a label path where `active`.

    x = x_line (+) (gamma_z (-) gamma_z^0), with gamma_z the label path (knots `points` [B,K,H,13] double, uniform in g arc length,
    read only at active rows) and gamma_z^0 the straight path between its own endpoints. Rotations compose as R_x = R_line Q,
    Q = Exp(Log(R_base^T R_z)), and the body velocity of R_x is Q^T (w_line - w_base) + w_z. Returns (xt, rt, up, xi, ug) as
    rfmp does: xt, up, ug in the dtype of target, rt, xi in double. Inactive rows are rfmp's values unchanged.
    """
    from openwam.model.action_flow import rfmp
    from .manifold import unpack, so3
    xt, rt, up, xi, ug = rfmp.training_path_from_state(state, target, t)
    rows = torch.where(active)[0]
    if not len(rows):
        return xt, rt, up, xi, ug
    z, s = points[rows].double(), t[rows].double()
    ids = torch.arange(len(rows), device=rows.device)
    zt, vz = DiscretePath(z, arc_velocity(z)[0]).sample(ids, s)
    z0, z1 = z[:, 0], z[:, -1]
    base, vb = interpolate(Product(), z0, z1, s[:, None, None]), Product.log(z0, z1)
    pz, rz, gz = unpack(zt)
    pb, rb, gb = unpack(base)
    q = so3.exp(so3.log(rb.transpose(-1, -2) @ rz))
    xt, rt, up, xi, ug = (v.clone() for v in (xt, rt, up, xi, ug))
    rotation = rt[rows] @ q
    xt[rows] = rfmp.pack(xt[rows, :, :3].double() + (pz - pb), rotation, xt[rows, :, 9:10].double() + (gz - gb)).to(xt.dtype)
    rt[rows] = rotation
    up[rows] = (up[rows].double() + vz[..., :3] - vb[..., :3]).to(up.dtype)
    ug[rows] = (ug[rows].double() + vz[..., 6:7] - vb[..., 6:7]).to(ug.dtype)
    xi[rows] = (q.transpose(-1, -2) @ (xi[rows] - vb[..., 3:6])[..., None]).squeeze(-1) + vz[..., 3:6]
    return xt, rt, up, xi, ug


def warm_start(path,a0,a1,knots=17):
    """Transfer a previous path's displacement to new endpoints as a guess.

    This changes initialization only. The new solve still evaluates its own
    fixed-endpoint energy; a previous noise sample is not a new label.
    """
    b=len(a0);t=torch.linspace(0,1,knots,device=a0.device,dtype=a0.dtype)
    ids=torch.arange(b,device=a0.device).repeat_interleave(knots)
    previous,_=path.sample(ids,t.repeat(b));previous=previous.reshape(b,knots,*a0.shape[1:])
    oldline=interpolate(Product(),path.points[:,0,None],path.points[:,-1,None],t[None,:,None,None])
    newline=interpolate(Product(),a0[:,None],a1[:,None],t[None,:,None,None])
    guess=Product.exp(newline,Product.log(oldline,previous));guess[:,0],guess[:,-1]=a0,a1
    return guess.detach()


class NetworkPath:
    """x=line_x plus the displacement of gamma_z from line_z.

    R_x = R_line Q, Q=Exp(Log(R_zbase^T R_z)). Its body derivative is
    Q^T omega_xline + omega_z - Q^T omega_zbase. This expression avoids
    differentiating Log at the cut locus and includes the moving base frame.
    Interior skipped rows call RFMP verbatim, so no tiny offset is introduced.
    Endpoint EEF10 fields are restored exactly. At s=1 this can differ by an
    ulp from upstream RFMP, which re-orthogonalizes/re-packs target rot6d;
    normalization_audit.py measures this unavoidable representation conflict.
    """
    def __init__(self, zpath, start_state, target_eef10, skipped):
        self.zpath, self.start_state, self.target = zpath, start_state, target_eef10
        self.skipped = skipped

    def sample(self, indices, s):
        from openwam.model.action_flow import rfmp
        from .manifold import unpack, so3
        ids = torch.as_tensor(indices, device=self.target.device, dtype=torch.long)
        t = torch.as_tensor(s, device=self.target.device, dtype=self.target.dtype)
        state = tuple(v[ids] for v in self.start_state)
        x, rx, up, wx, ug = rfmp.training_path_from_state(state, self.target[ids], t)
        velocity = torch.cat((up.double(), wx, ug.double()), -1)
        active = ~self.skipped[ids]
        if active.any():
            ii, ss = ids[active], t[active].double()
            z, vz = self.zpath.sample(ii, ss)
            z0, z1 = self.zpath.points[ii, 0], self.zpath.points[ii, -1]
            base = interpolate(Product(), z0, z1, ss[:, None, None])
            vb = Product.log(z0, z1)
            pz, rz, gz = unpack(z); pb, rb, gb = unpack(base)
            # Q itself equals Exp(Log(Q)) on SO(3), but use the requested
            # composition explicitly; this is never elementwise matrix mixing.
            q = so3.exp(so3.log(rb.transpose(-1, -2) @ rz))
            pr = x[active, :, :3].double() + pz - pb
            gr = x[active, :, 9:10].double() + gz - gb
            rr = rx[active] @ q
            x = x.clone(); x[active] = rfmp.pack(pr, rr, gr).to(x.dtype)
            ww = (q.transpose(-1, -2) @ (wx[active] - vb[..., 3:6])[..., None]).squeeze(-1) + vz[..., 3:6]
            velocity[active] = torch.cat((up[active].double() + vz[..., :3] - vb[..., :3], ww,
                                          ug[active].double() + vz[..., 6:7] - vb[..., 6:7]), -1)
        # Exact stored endpoint values, including EEF10's float32 roundoff.
        x = torch.where((t == 0)[:, None, None], rfmp.pack(*state), x)
        x = torch.where((t == 1)[:, None, None], self.target[ids], x)
        return x, velocity

    def sample_state(self, indices, s):
        """Double precision geometric state for independent derivative checks.

        Unlike sample(), this does not cast rotations into network float32.
        """
        from .manifold import unpack, pack, so3
        ids = torch.as_tensor(indices, device=self.target.device, dtype=torch.long)
        t = torch.as_tensor(s, device=self.target.device, dtype=torch.float64)
        p0, r0, g0 = (v[ids].double() for v in self.start_state)
        r1 = so3.rot6d_to_matrix(self.target[ids, :, 3:9].double())
        wx = so3.log(r0.transpose(-1, -2) @ r1)
        px = (1-t[:,None,None])*p0 + t[:,None,None]*self.target[ids,:,:3].double()
        gx = (1-t[:,None,None])*g0 + t[:,None,None]*self.target[ids,:,9:10].double()
        rx = r0 @ so3.exp(t[:,None,None]*wx)
        z, vz = self.zpath.sample(ids, t)
        z0, z1 = self.zpath.points[ids,0], self.zpath.points[ids,-1]
        zb = interpolate(Product(),z0,z1,t[:,None,None]); vb = Product.log(z0,z1)
        pz,rz,gz = unpack(z); pb,rb,gb = unpack(zb)
        q = so3.exp(so3.log(rb.transpose(-1,-2)@rz))
        active = ~self.skipped[ids]
        q = torch.where(active[:,None,None,None],q,torch.eye(3,device=q.device,dtype=q.dtype))
        offset = active[:,None,None]
        state = pack(px+offset*(pz-pb),rx@q,gx+offset*(gz-gb))
        state = torch.where((t==0)[:,None,None],pack(p0,r0,g0),state)
        state = torch.where((t==1)[:,None,None],pack(self.target[ids,:,:3].double(),r1,self.target[ids,:,9:10].double()),state)
        w = (q.transpose(-1,-2)@(wx-vb[...,3:6])[...,None]).squeeze(-1)+vz[...,3:6]
        v = torch.cat((self.target[ids,:,:3].double()-p0+offset*(vz[...,:3]-vb[...,:3]),
            torch.where(offset,w,wx),self.target[ids,:,9:10].double()-g0+offset*(vz[...,6:7]-vb[...,6:7])),-1)
        return state,v
