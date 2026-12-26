"""Fit the Old Bazaar kettle and shop templates to the four-view reference sheets."""
import json
from math import pi, sin, cos

import numpy as np
from multiview import ROOT, Views, compose, export, material

BASE = ROOT / "docs/bazaar"


class Mesh:
    """Build grids in image coordinates with +Z facing the viewer."""

    def __init__(self):
        self.data, self.faces = [], []
        self.groups = []

    def part(self, name):
        self.groups.append((name, len(self.faces)))

    def patch(self, rows, direction, wrap=False):
        # XYZ and UV in pixels. Split normals at patch boundaries.
        a = np.asarray(rows, float)
        h, w = a.shape[:2]
        pts = a.reshape(-1,5)
        xyz = pts[:,:3]*[1,-1,1]
        ii = np.arange(h*w).reshape(h,w)[:-1,:-1].flatten()
        quads = ii[:,None]+[0,1,w+1,w]
        f = quads[:,[0,1,2,0,2,3]].reshape(-1,3)
        v = xyz[f]
        n = np.cross(v[:,1]-v[:,0],v[:,2]-v[:,0])
        length = np.linalg.norm(n,axis=1)
        valid = length>1e-6
        n, f = n[valid]/length[valid,None], f[valid]
        # Use one reference normal to set the winding of the entire patch.
        if np.dot(n[0],direction)<0:
            n,f = -n,f[:,::-1]
        normals = np.zeros_like(xyz)
        for col in f.T:
            np.add.at(normals,col,n)
        if wrap:
            normals[::w] += normals[w-1::w]
            normals[w-1::w] = normals[::w]
        used, ix = np.unique(f,return_inverse=True)
        normals = normals[used]
        normals /= np.linalg.norm(normals,axis=1)[:,None]
        self.faces.extend(ix.reshape(-1,3)+len(self.data))
        self.data.extend(np.column_stack([xyz[used],normals,pts[used,3:]/1254]))

    def lathe(self, x, z, profile, count, mapping=None):
        # Profile goes from bottom to top. Keep cap normals separate.
        rows=[]
        for y,r in profile:
            row=[]
            for theta in np.linspace(0,2*pi,count+1):
                s,c=sin(theta),cos(theta)
                uv=mapping(y,r,s,c,theta) if mapping else (x+r*s,y)
                row.append((x+r*s,y,z+r*c,*uv))
            rows.append(row)
        self.patch(rows,(0,0,1),True)
        for ring,sign in [(rows[0],-1),(rows[-1],1)]:
            center=(x,ring[0][1],z,*ring[0][3:])
            self.patch([ring,[center]*len(ring)],(0,sign,0))

    def sweep(self, path, count, fat=1, close=True, mapping=None,inside=False):
        # A round cross-section following a path in the illustration plane.
        lines=[]
        tangent=np.gradient(np.array(path,float)[:,:2],axis=0)
        for (x,y,r,z),(dx,dy) in zip(path,tangent):
            length=np.hypot(dx,dy)
            tx,ty=-dy/length,dx/length
            line=[]
            for t in np.linspace(0,2*pi,count+1):
                u,v=x+tx*r*sin(t),y+ty*r*sin(t)
                uv=mapping(x,y,r,t) if mapping else (u,v)
                line.append((u,v,z+fat*r*cos(t),*uv))
            lines.append(line)
        self.patch(lines,(0,0,-1 if inside else 1),True)
        if close:
            for index,sign in [(0,-1),(-1,1)]:
                x,y,r,z=path[index]
                dx,dy=tangent[index]
                center=(x,y,z,*lines[index][0][3:])
                self.patch([lines[index],[center]*(count+1)],(sign*dx,-sign*dy,0))


def kettle(m,level):
    n=(48,32,16)[level]
    def pattern(y,r,s,c,t):
        # Repeat the central lotus panel eight times, with a continuous UV at each fold.
        return (731+184*(2/pi)*np.arcsin(sin(4*t)),y)
    def brass(y,r,s,c,t):
        return (710+min(130,r*.78)*s,y)
    rings=[(1216,343),(1206,363),(1174,371),(1160,375),(1138,405),
           (1102,426),(1045,443),(972,454),(867,453),(788,441),
           (719,411),(669,375),(619,309),(585,254)]
    if level:
        rings=[rings[i] for i in ((0,2,3,5,7,8,10,12,13) if level==1 else (0,3,5,7,10,13))]
    m.part("Body")
    m.lathe(701,0,rings,n,pattern)
    rim=[(618,254),(610,266),(572,266),(560,251)] if level<2 else [(618,266),(560,266)]
    m.lathe(701,0,rim,n,brass)
    m.part("Lid")
    lid=[(560,248),(524,230),(474,186),(444,134),(418,70)]
    m.lathe(701,0,lid if level<2 else lid[::2],n,pattern)
    knob=[(432,71),(410,78),(396,54),(361,84),(320,84),(298,59),(284,28)]
    m.lathe(701,0,knob if level<2 else knob[::2],(24,10,6)[level],brass)
    m.part("Handle")
    k=(12,6,4)[level]
    handle=[(377,569),(386,504),(313,393),(300,326),(313,255),
            (362,183),(439,132),(513,119),(888,119),(960,124),
            (1035,171),(1084,241),(1098,309),(1082,392),(1028,477),(1021,578)]
    if level==2:
        handle = [handle[i] for i in (0,1,3,4,6,9,11,12,14,15)]
    m.sweep([(x,y,31,0) for x,y in handle],k)
    grip=[(432,49),(452,67),(482,69),(496,55),
             (503,66),(515,58),(541,48),(655,75),(714,78),(762,74),(880,49),
             (913,59),(920,69),(937,60),(961,62),(970,44)]
    m.sweep([(x,119,r,0) for x,r in grip[::(1,3,3)[level]]],k)
    for x in (379,1024):
        m.sweep([(x,523,24,0),(x,539,41,0),(x,616,39,0),(x,642,18,0)],k)
        if level<2:
            m.lathe(x,0,[(683,48),(650,52),(618,36)],k,lambda y,r,s,c,t:(708+115*s,579))
    # Flared lip, inner wall and recessed dark cap.
    m.part("Spout")
    spout=[(349,831,111,0),(301,818,129,0),(250,790,120,0),(209,740,91,0),
           (190,654,67,0),(162,569,59,0),(130,517,61,0),(95,480,75,0)]
    m.sweep(spout,k,close=False)
    def throat(x,y,r,t):
        return (96+38*sin(t),477+9*cos(t))
    inner=[(95,480,60,0),(130,517,48,0),(162,569,41,0)]
    m.sweep(inner,k,close=False,mapping=throat,inside=True)
    # Annular brass edge. Endpoint tangent matches both sweeps.
    dx,dy=35/np.hypot(35,37),37/np.hypot(35,37)
    def ring(x,y,r):
        return [(x+dy*r*sin(t),y-dx*r*sin(t),r*cos(t),122+20*sin(t),506)
                for t in np.linspace(0,2*pi,k+1)]
    m.patch([ring(95,480,75),ring(95,480,60)],(-1,1,0))
    dx,dy=32/np.hypot(32,52),52/np.hypot(32,52)
    m.patch([ring(162,569,41),[(162,569,0,90,480)]*(k+1)],(-1,1,0))


def kiosk(m,level):
    # Each wall is rectified independently. The shop faces +Z, the roof is +Y.
    stone=(205,272,246,494)
    brick=(289,102,326,123)
    cream=(373,491,680,504)
    teal=(328,983,736,989)
    shade=(515,815,555,920)
    def block(x,y,x2,y2,z0,z,front,sides=None,top=None,rear=None):
        def panel(a,b,c,d,uv,normal):
            if len(uv)==4:
                u,v,r,s=uv
                uv=(u,v,r,v,u,s,r,s)
            m.patch([[(*a,*uv[:2]),(*b,*uv[2:4])],
                     [(*c,*uv[4:6]),(*d,*uv[6:])]],normal)
        l=(x,y,z)
        r=(x2,y,z)
        a=(x,y2,z)
        b=(x2,y2,z)
        L=(x,y,z0)
        R=(x2,y,z0)
        A=(x,y2,z0)
        B=(x2,y2,z0)
        panel(l,r,a,b,front,(0,0,1))
        panel(R,L,B,A,rear or front,(0,0,-1))
        panel(l,L,a,A,sides or front,(-1,0,0))
        panel(r,R,b,B,sides or front,(1,0,0))
        panel(L,R,l,r,top or sides or front,(0,1,0))
        panel(A,B,a,b,top or sides or front,(0,-1,0))

    # Reuse the side panel for the lower back. Recess the service opening.
    upper=(221,196,889,171,221,577,889,577)
    side=(923,196,1091,259,922,725,1091,689)
    lower=(930,747,1095,715,930,1124,1095,1030)
    m.part("Walls")
    block(172,1146,932,1206,-570,74,(147,1141,891,1171,147,1187,891,1223),
          (924,1171,1118,1038,924,1212,1118,1072),(360,1152,553,1163))
    block(200,569,902,1146,-545,-134,shade,lower,cream,lower)
    for x in (200,806):
        block(x,572,x+96,1146,-134,0,(828,880,891,1100),(844,882,881,1032))
    block(200,177,902,575,-545,0,upper,side,brick)
    block(197,557,905,582,-548,6,(283,562,821,577),cream)
    m.part("Roof")
    block(190,133,912,180,-562,22,(161,151,903,121,161,192,903,166),cream)
    block(203,56,899,133,-544,0,(271,69,808,43,271,136,808,116),brick,brick)
    for x in (196,830):
        for z in (15,-481):
            block(x,30,x+76,133,z-77,z,(826,29,894,114),brick,brick)
    m.part("Trim")
    block(363,482,733,507,0,55,(373,488,687,509),cream)
    for x in (198,847):
        block(x,184,x+56,1146,-39,34,stone,stone)
        for y,h in [(252,28),(511,55),(553,30),(1068,78)]:
            block(x-10,y,x+66,y+h,-47,47,(204,519,251,537),cream)
    if level<2:
        for y,centers in [(180,[237,324,402,680,769,863]),(507,[416,547,666])]:
            for x in centers:
                block(x-30,y,x+30,y+39,2,43,(300,195,344,219),stone)
                block(x-16,y+39,x+16,y+54,5,31,(311,215,338,235),stone)
    # Carved counter, projecting trim and teal jambs.
    m.part("Counter")
    block(263,988,838,1146,-134,15,(258,988,779,1000,258,1124,779,1136),teal)
    block(250,965,850,990,-134,47,(262,969,766,980,262,983,766,995),teal,(319,969,553,974))
    for x in (262,793):
        block(x,705,x+42,965,-90,18,(267,842,292,944),teal)
        block(x-12,805,x+54,827,-72,22,(267,824,303,837),teal)

    # Striped awning and folded scalloped hem.
    m.part("Awning")
    def canopy(a,b,normal):
        m.patch([a,b],normal)
    upper_edge=[(200,578,1,242,587),(902,578,1,886,587)]
    lower_edge=[(182,682,182,133,676),(920,682,182,830,676)]
    canopy(upper_edge,lower_edge,(0,1,1))
    bottom=[(200,694,1,184,693),(902,694,1,722,693)]
    for i,d in [(0,-1),(1,1)]:
        side_top = [(*pt[:3],416,620) for pt in (upper_edge[i],lower_edge[i])]
        canopy(side_top,[(*bottom[i][:3],420,635),(lower_edge[i][0],694,182,421,640)],(d,0,0))
    canopy(bottom,[(182,694,182,184,705),(920,694,182,722,705)],(0,-1,0))
    steps=22 if level<2 else 2
    row1,row2=[],[]
    for i in range(steps+1):
        s=i/steps
        x=182+738*s
        u=130+700*s
        row1.append((x,682,182,u,682))
        row2.append((x-5,739+9*(i%2),191,u-8,726))
    canopy(row1,row2,(0,0,1))
    canopy([(x,y,z-3,u,v) for x,y,z,u,v in row1],row2,(0,0,-1))
    if level<2:
        for j in range(3):
            count=(16,8)[level]
            path=[]
            for i in range(count+1):
                t=i/count
                path.append((216+222*(j+t),726+58*4*t*(1-t),13+2*(i%2),199))
            m.sweep(path,(8,5)[level],mapping=lambda x,y,r,t:(451+9*sin(t),781+6*cos(t)))
    # Cup stack and copper kettle stand clear of the back wall.
    m.part("Cups")
    for x,y in [(595,965),(635,965),(670,965),(708,965),(686,928)]:
        m.lathe(x,3,[(y,13),(y-33,17),(y-38,18)],(12,8,5)[level],
                lambda h,r,s,c,t:(585+14*s,961+h-y))
    m.part("Stove")
    m.lathe(427,0,[(965,68),(933,70)],(16,10,6)[level],lambda y,r,s,c,t:(419+60*s,y-2))
    m.lathe(427,0,[(933,48),(921,59),(886,55),(871,36),(853,42),(843,8)],
            (24,14,8)[level],lambda y,r,s,c,t:(419+r*s*.92,y))
    if level<2:
        m.sweep([(427+47*cos(t),854-49*sin(t),4,0) for t in np.linspace(0,pi,13)],6,
                mapping=lambda *args:(401,890))
        m.sweep([(475,908,12,0),(491,896,10,0),(501,867,7,0),(519,859,6,0)],7,
                mapping=lambda *args:(447,895))


def fit(mesh, views, height, kettle_model):
    data = np.array(mesh.data)
    v = data[:,:3].copy()
    v -= (v.min(0)+v.max(0))/2
    v[:,1] -= v[:,1].min()
    # Derive proportions from both pairs of silhouettes, keeping authored offsets.
    v *= height*np.array([views.width,1,views.depth])/np.ptp(v,axis=0)
    normals = data[:,3:6]/(height*np.array([views.width,1,views.depth])/np.ptp(data[:,:3],axis=0))
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    parts = {}
    for i,(name,start) in enumerate(mesh.groups):
        stop = mesh.groups[i+1][1] if i+1<len(mesh.groups) else len(mesh.faces)
        faces = np.asarray(mesh.faces[start:stop])
        center = normals[faces].mean(1)
        camera = np.argmax(center[:,[2,0,2,0]]*[1,1,-1,-1],axis=1)
        if kettle_model:
            # Keep the spout and handle out of the end-on projection of the enamel.
            camera = np.where(data[faces,2].mean(1)>=0,0,2)
            if name=="Handle":
                camera = np.where(np.abs(center[:,0])>.76,np.where(center[:,0]>0,1,3),camera)
        elif name not in ("Walls","Roof"):
            camera[:] = 0
        key, ix = np.unique(faces*4+camera[:,None],return_inverse=True)
        ids, view = divmod(key,4)
        x,y,z = data[ids,:3].T
        y = -y
        if kettle_model:
            u = np.choose(view,[(x-19)/1135,.5-z/907,1-(x-19)/1135,.5+z/907])
            t = np.interp(y,[44,200,280,420,558,620,720,1076,1216],
                          [0,.14,.21,.325,.424,.487,.56,.864,1])
            if name=="Handle":
                u = np.where(view%2==1,.5-z/1160,u)
            if name=="Body":
                # Keep the spout's painted flange on the removable part.
                u = np.where(view==0,.609+np.abs(x-701)/1180,.421-np.abs(x-701)/1180)
            if name=="Spout":
                u = np.where(view==0,(x-19)/1135,1-(x-19)/1135)
                t = .35+(y-455)/1150
        else:
            u = np.choose(view,[(x-172)/760,(185-z)/747,(932-x)/760,(z+562)/747])
            t = (y-30)/1176
            if name=="Walls":
                u = np.where((view==0)&(z<0),.46,u)
                t = np.where((view==0)&(z<0),.68,t)
            if name in ("Trim","Cups","Counter","Stove","Awning"):
                # Local landmarks keep the little kettle, folded cloth and cups legible.
                a,b = data[ids,6:8].T*1254
                u = np.interp(a,[111,195,262,419,585,767,852,935],
                                [.04,.06,.175,.342,.553,.82,.925,.97])
                t = np.interp(b,[26,180,580,680,728,815,888,965,989,1130,1210],
                                [0,.145,.472,.55,.584,.658,.736,.796,.82,.937,1])
                if name=="Awning":
                    garland = b>747
                    u = np.where(garland,.24+.008*np.sin(x*.19),u)
                    t = np.where(garland,.63+.005*np.cos(y*.25),t)
        parts[name] = compose(v[ids],normals[ids],ix.reshape(-1,3),view,u,t)
    return parts


def build(name,recipe,height):
    folder = BASE/name
    views = Views(folder/"views.png")
    levels = []
    for level,size in enumerate((1024,512,256)):
        mesh = Mesh()
        recipe(mesh,level)
        parts = fit(mesh,views,height,recipe==kettle)
        atlas = views.atlas(size)
        levels.append(export(folder/f"lod{level}.glb",parts,atlas,
                             material(atlas) if recipe==kettle else None))
    info = dict(method="Four-view template fit",levels=levels)
    (folder/"model.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf8")
    print(name,[level["triangles"] for level in levels])


if __name__=="__main__":
    build("kiosk",kiosk,5.6)
    build("kettle",kettle,.31)
