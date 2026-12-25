"""Periodic cylindrical materials. UV origin is bottom left, PNG origin is top left."""
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree


def sat(a):
    return np.clip(a, 0., 1.)


def mix(a, b, t):
    return a + (b-a)*t


def paint(shape, finish, size, folder):
    # Sample procedural details above the target resolution to keep thin bands stable.
    n = min(1024, size*2)
    rng = np.random.default_rng(8761)
    axis = (np.arange(n,dtype=np.float32)+.5)/n
    x,y = np.meshgrid(axis-.5, (.975-axis)/.95)
    y = sat(y)
    def noise(scale):
        grid = rng.normal(size=(scale,scale)).astype("f")
        return map_coordinates(grid,[y*scale,x*scale],order=3,mode="grid-wrap")
    clouds = .6*noise(7)+.32*noise(17)+.24*noise(36)+.12*noise(84)
    grain = noise(min(460,n))
    def line(d, w=.00165):
        return sat(.5 + (w-np.abs(d))*n*.8)
    def band(lo, hi):
        return line(y-(lo+hi)*.5, (hi-lo)*.5)
    def fold(x, freq):
        return (x*freq+.5)%1-.5
    def tone(a,b,t):
        return mix(np.array(a,'f'),np.array(b,'f'),sat(t)[...,None])

    if finish == "source":
        rgba, ys, center, radius = shape
        row = (1-y)*(len(ys)-1)
        r = np.maximum(np.interp(row,np.arange(len(ys)),radius)-3,0)
        col = np.interp(row,np.arange(len(ys)),center)+r*np.sin(x*np.pi)
        rgb = np.stack([map_coordinates(rgba[...,i].astype("f"),[row+ys[0],col],order=1)
                        for i in range(3)],axis=-1)
        # Desaturate baked highlights only slightly. Blend the two side edges into a repeat.
        rgb = mix(rgb,(rgb+rgb[:,::-1])*.5,sat((abs(x)-.41)/.085)[...,None])
        metal = sat((rgb[...,0]-rgb[...,2]-25)/70)*sat((rgb[...,0]-92)/70)*.83
        rough = .39-metal*.12
        height = .25*metal+.012*grain
        ao = 1-.05*metal
    else:
        antique = finish == "antique"
        patina = sat(.34 + .33*clouds+.11*noise(144)+.07*grain)
        # The fixed fractions form a decorative scheme for lidded jars.
        trim = np.maximum.reduce([band(a,b) for a,b in [
            (0,.028),(.037,.048),(.137,.146),(.165,.207),(.218,.226),
            (.334,.345),(.57,.581),(.69,.703),(.711,.766),(.86,.87),(.88,.918),(.961,1)]])
        border = np.maximum.reduce([line(y-t,.0017) for t in
            (.057,.126,.155,.183,.211,.321,.352,.563,.593,.68,.72,.748,.773,.853,.926,.951)])
        # Two rows of tapering gold petals around the shoulder and foot.
        petal = np.zeros_like(y)
        for start,span,count in ((.237,.081,10),(.673,-.077,10),(.064,.053,8),(.845,-.066,12)):
            p = (y-start)/span
            u = abs(fold(x,count))
            inside = (p>=0)&(p<=1)
            outline = line((u-.425*sat(np.sin(np.pi*sat(p)**.72))**.83)/count,.0016)
            veins = line(u/count,.0013)*(p>.17)*(p<.69)
            petal = np.maximum(petal, inside*np.maximum(outline,veins))
        # A repeating enamel guilloche across the fittings.
        engraving = np.maximum.reduce([line(abs(y-t)-.010*(1-2*abs(fold(x,20))),.0017)
                                       for t in (.185,.736,.898)])
        strips = np.maximum.reduce([band(t-.0025,t+.0025) for t in (.169,.201,.715,.759,.885,.912)])
        rivets = np.maximum.reduce([line(np.hypot(fold(x,20)/20,y-t),.003)
                                     for t in (.185,.736,.898)])
        if antique:
            # Craquelure is generated in periodic material space, including the seam.
            points = rng.random((490,2))
            tree = cKDTree(points,boxsize=1)
            dist,_ = tree.query(np.stack(((x+clouds*.007)%1,(y+noise(29)*.004)%1),axis=-1), k=2)
            cracks = sat(1-(dist[...,1]-dist[...,0])/.0025).astype("f")
            filigree = line(abs(y-.457)-.064*np.sin(6*np.pi*x)**2,.0023)
            peacock = np.cos(np.pi*12*x)*.5+.5
            inlay = np.maximum(filigree,line(abs(y-.457)-.036*peacock,.0015))*band(.358,.556)
            glaze = tone([18,65,65],[107,174,149],.49+.31*clouds+.12*np.sin(y*93+x*2*np.pi))
            glaze *= (1-.34*cracks)[...,None]
            alloy = tone([87,44,19],[225,163,78],.66+.27*clouds+.07*grain)
            wear = sat((patina-.5)*2.8)
            alloy = mix(alloy,np.array([39,107,88],'f'),wear[...,None])
            depth = -.16*cracks+.042*grain+.05*noise(95)
            gloss = .33+.11*patina
        else:
            # A central eight-point compass with concentric rings and flanking stars.
            dx = fold(x,3)/3
            dy = y-.456
            radius = np.hypot(dx,dy)
            angle = np.arctan2(dy,dx)
            star = .044+.042*(1-abs(fold(angle/(2*np.pi),8))*2)**2
            goldstar = np.maximum.reduce([line(radius-star,.0024),line(radius-star*.73,.0014),
                       line(radius-.026,.003),line(radius-.091,.0014),line(radius-.097,.001)])
            rays = line(np.sin(angle*8)*radius,.0011)*(radius<star*.72)*(radius>.027)
            dots = line(np.hypot(fold(angle/(2*np.pi),16)*.036,radius-.078),.0024)
            inlay = np.maximum.reduce([goldstar,rays,dots])
            leaf = abs(fold((x-1/6),3))/3
            inlay = np.maximum(inlay,line(leaf+.65*abs(dy)-.048,.002))
            inlay = np.maximum(inlay,line(leaf+abs(dy)-.021,.0015))
            lights = .106+.09*clouds+.035*grain+.57*np.exp(-((y-.55)/.15)**2)
            glaze = tone([6,14,48],[7,123,138],lights)
            glaze = mix(glaze,np.array([3,20,52],'f'),(.72*sat((.091-radius)*850))[...,None])
            gem = tone([5,80,113],[72,255,226],.6-.34*dy/.021+.22*np.cos(angle*6))
            glaze = mix(glaze,gem,sat((.022-radius)*n)[...,None])
            alloy = tone([168,82,17],[255,216,121],.63+.24*clouds+.08*grain)
            depth = 2.3*sat(1-(radius/.021)**2)+.014*grain
            gloss = .285+.04*clouds
        gold = np.maximum.reduce([trim,border,petal,inlay])
        rgb = mix(glaze,alloy,gold[...,None])
        rgb *= (1-.42*engraving+.15*strips+.17*rivets)[...,None]
        height = depth+1.15*trim+.55*border+.65*petal+.85*inlay-.6*engraving+.5*strips+.8*rivets
        metal = gold*(.86-.63*wear if antique else .85)
        rough = mix(gloss,(.37+.32*wear if antique else .26+.06*patina),gold)
        cavity = sat(gaussian_filter(height,n*.003,mode="wrap")-height)
        ao = 1-.45*cavity-.20*engraving
        rgb *= (1-.29*cavity+.025*grain)[...,None]

    def shrink(a):
        if n == size:
            return a
        return a.reshape(size,2,size,2,*a.shape[2:]).mean(axis=(1,3))
    relief = gaussian_filter(height,n*.00135,mode="wrap")
    vx = (np.roll(relief,1,axis=1)-np.roll(relief,-1,axis=1))*n*.00085
    vy = np.gradient(relief,axis=0)*n*.0017
    normal = shrink(np.stack([vx,vy,np.ones_like(vx)],axis=-1))
    normal /= np.linalg.norm(normal,axis=2,keepdims=True)
    mask = np.stack([metal,ao,np.zeros_like(metal),1-rough],axis=2)
    folder.mkdir(exist_ok=True)
    for name, pixels in (("albedo",shrink(rgb)/255),("normal",normal*.5+.5),("mask_orm",shrink(mask))):
        if not np.isfinite(pixels).all():
            raise ValueError(f"Non-finite values in {name} texture")
        Image.fromarray(np.rint(255*sat(pixels)).astype("uint8")).save(folder/(name+".png"))
