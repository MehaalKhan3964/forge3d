"use strict";
const $ = id => document.getElementById(id);
const catalog = [
  {id:"vendor", category:"Character", name:"Chai vendor", angle:-.16, pitch:.04,
   icon:"M5 10C2 4 10 1 14 3c4 0 7 3 5 7M5 10l13-6M6 10v2a6 6 0 0 0 12 0V9M3 22c1-5 6-5 6-5m6 0s5 0 6 5",
   note:"A four-view silhouette reconstruction with separate head, torso and legs. The profile views guide the depth of the turban and waistcoat. Static A-pose, no skeleton."},
  {id:"talwar", category:"Weapon", name:"Sun talwar", angle:-.24, pitch:.04,
   icon:"M3 21l7-7m-5-3 8 8m-3-6Q17 9 21 3q3 6-9 13M2 19l3 3",
   note:"The side silhouettes control blade thickness. Select the guard or pommel to inspect the two different engravings."},
  {id:"kiosk", category:"Building", name:"Chai shop", angle:-.43, pitch:.16,
   icon:"M4 11v10h16V11M2 11l2-5h16l2 5Q20 15 17 11Q14 15 12 11Q9 15 7 11Q4 15 2 11M5 6V3h14v3M8 21v-5h8v5",
   note:"Four elevations fit a custom shop template. The awning, trim and counter can be removed independently. Compare the service door with the rear drawing."},
  {id:"kettle", category:"Prop", name:"Lotus kettle", angle:.34, pitch:.13,
   icon:"M8 10Q6 2 13 2Q21 2 19 10M8 10h11q6 6 0 11H8q-4-3-3-7L2 9l4 1 2 2M12 7h3",
   note:"Four views fit a turned body and curved handle. Rotate from the lotus on the front to the paisley on the back. The lid and spout lift out as separate parts."}
];
catalog.push({...catalog[0],id:"mobile",name:"Vendor · Mobile",source:"vendor",
  note:"Six pieces share a 512 px atlas at LOD0. Inspect the arm and leg cuts with Explode. Static mesh, no skeleton."});
const local=$("local-build")?JSON.parse($("local-build").textContent):null;
if(local){
  catalog.splice(0,catalog.length,{id:"asset",name:"My assembly",angle:-.28,pitch:.08});
  document.querySelector(".collection").textContent="Local preview";
  $("assets").remove();
}
const canvas=$("model"), gl=canvas.getContext("webgl2",{antialias:true,alpha:true});
let selected=0,lod=0,mode=0,yaw=0,pitch=0,zoom=1,drag=null,serial=0,frame=0,previous=0,renderer;
const number=n=>n.toLocaleString("en-US");
function pressed(group,index){
  Array.from($(group).children).forEach((b,i)=>b.setAttribute("aria-pressed",String(index===i)));
}
function makeRenderer(){
  const program=gl.createProgram();
  function shader(type,code){
    const sh=gl.createShader(type);
    gl.shaderSource(sh,code);gl.compileShader(sh);
    if(!gl.getShaderParameter(sh,gl.COMPILE_STATUS))throw Error(gl.getShaderInfoLog(sh));
    gl.attachShader(program,sh);
  }
  shader(gl.VERTEX_SHADER,`#version 300 es
    layout(location=0) in vec3 position;
    layout(location=1) in vec3 normal;
    layout(location=2) in vec2 texcoord;
    uniform vec4 camera;
    out vec3 N;
    out vec2 uv;
    void main(){
      float a=camera.x,b=camera.y;
      mat3 r=mat3(1.,0.,0.,0.,cos(b),sin(b),0.,-sin(b),cos(b))*mat3(cos(a),0.,-sin(a),0.,1.,0.,sin(a),0.,cos(a));
      vec3 p=r*position;
      gl_Position=vec4(p.xy*camera.zw,-p.z,1.);
      N=r*normal;uv=texcoord;
    }`);
  shader(gl.FRAGMENT_SHADER,`#version 300 es
    precision highp float;
    in vec3 N;
    in vec2 uv;
    uniform sampler2D albedo, surface;
    uniform int pass;
    out vec4 color;
    void main(){
      if(pass==3){color=vec4(.76,.97,.91,1.);return;}
      vec3 n=normalize(N);
      float key=max(dot(n,normalize(vec3(-.6,.92,.83))),0.);
      float fill=max(dot(n,normalize(vec3(.86,.3,-.48))),0.);
      float edge=pow(1.-abs(n.z),4.);
      vec3 base=texture(albedo,uv).rgb;
      vec2 mr=texture(surface,uv).bg;
      float metal=mr.x, gloss=1.-mr.y;
      vec3 reflection=reflect(vec3(0.,0.,-1.),n);
      float stripe=exp(-pow(abs(reflection.y-.42+.28*reflection.x)*5.,2.));
      float glint=pow(max(0.,dot(reflection,normalize(vec3(-.68,.61,.54)))),32.);
      vec3 c=base*(.76+.31*key+.09*fill);
      c+=vec3(.12,.18,.21)*edge*(.5+gloss);
      c+=mix(vec3(1.),base,metal*.7)*gloss*gloss*(.36*stripe+.8*glint);
      c+=metal*base*(.14*reflection.y+.08*fill);
      if(pass==1)c=vec3(.93,.81,.64)*(.36+.64*key)+vec3(.4,.55,.61)*fill+.09*edge;
      if(pass==2)c=vec3(.08,.19,.21)*(.65+key);
      color=vec4(c,1.);
    }`);
  gl.linkProgram(program);
  if(!gl.getProgramParameter(program,gl.LINK_STATUS))throw Error(gl.getProgramInfoLog(program));
  gl.useProgram(program);gl.enable(gl.DEPTH_TEST);
  const camera=gl.getUniformLocation(program,"camera"),pass=gl.getUniformLocation(program,"pass");
  const attributes=[3,3,2].map((n,i)=>{
    const b=gl.createBuffer();gl.bindBuffer(gl.ARRAY_BUFFER,b);
    gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,n,gl.FLOAT,false,0,0);return b;
  });
  const triangles=gl.createBuffer(),lines=gl.createBuffer();
  const units=["albedo","surface"].map((name,i)=>{
    const texture=gl.createTexture();
    gl.activeTexture(gl.TEXTURE0+i);
    gl.uniform1i(gl.getUniformLocation(program,name),i);
    gl.bindTexture(gl.TEXTURE_2D,texture);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_MIN_FILTER,gl.LINEAR_MIPMAP_LINEAR);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_S,gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D,gl.TEXTURE_WRAP_T,gl.CLAMP_TO_EDGE);
    return texture;
  });
  let count=0;
  function upload(m,images){
    [m.pos,m.normals,m.uv].forEach((array,i)=>{
      gl.bindBuffer(gl.ARRAY_BUFFER,attributes[i]);gl.bufferData(gl.ARRAY_BUFFER,array,gl.STATIC_DRAW);
    });
    const t=m.indices,e=new Uint16Array(2*t.length);count=t.length;
    for(let i=0;i<t.length;i+=3)e.set([t[i],t[i+1],t[i+1],t[i+2],t[i+2],t[i]],2*i);
    for(const [b,array] of [[triangles,t],[lines,e]]){
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,b);gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,array,gl.STATIC_DRAW);
    }
    units.forEach((texture,i)=>{
      gl.activeTexture(gl.TEXTURE0+i);
      gl.bindTexture(gl.TEXTURE_2D,texture);
      if(images[i])gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,images[i]);
      else gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,1,1,0,gl.RGBA,gl.UNSIGNED_BYTE,new Uint8Array([0,209,0,255]));
      gl.generateMipmap(gl.TEXTURE_2D);
    });
  }
  function draw(){
    const d=Math.min(devicePixelRatio,2),w=Math.round(canvas.clientWidth*d),h=Math.round(canvas.clientHeight*d);
    if(!w||!h||!count)return;
    if(w!==canvas.width||h!==canvas.height){canvas.width=w;canvas.height=h}
    gl.viewport(0,0,w,h);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
    const scale=Math.min(w*1.65,h*(canvas.clientHeight<400?1.31:1.49))*zoom;
    gl.uniform4f(camera,yaw,pitch,scale/w,scale/h);gl.uniform1i(pass,mode);
    gl.enable(gl.POLYGON_OFFSET_FILL);gl.polygonOffset(1,1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,triangles);gl.drawElements(gl.TRIANGLES,count,gl.UNSIGNED_SHORT,0);
    if(mode===2){
      gl.disable(gl.POLYGON_OFFSET_FILL);gl.uniform1i(pass,3);
      gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,lines);gl.drawElements(gl.LINES,2*count,gl.UNSIGNED_SHORT,0);
    }
    $("shadow").style.opacity=Math.max(0,1-1.5*Math.abs(pitch));
    $("shadow").style.bottom=(45-scale/h*24.5)+"%";
  }
  return {upload,draw};
}

function draw(){renderer?.draw()}
function spin(on){
  cancelAnimationFrame(frame);frame=0;
  $("spin").setAttribute("aria-pressed",String(on));
  if(on){previous=performance.now();frame=requestAnimationFrame(tick)}
}
function tick(now){
  yaw+=Math.min(60,now-previous)*.00064;previous=now;draw();frame=requestAnimationFrame(tick);
}
function reset(){
  spin(false);yaw=catalog[selected].angle;pitch=catalog[selected].pitch;zoom=1;draw();
}
function orbit(dx,dy){
  spin(false);yaw+=dx;pitch=Math.max(-1.49,Math.min(1.49,pitch+dy));draw();
}
function magnify(factor){zoom=Math.max(.5,Math.min(2.5,zoom*factor));draw()}
let objectURL=null,activeImages=[];
function release(){
  for(const image of activeImages)image.close();
  activeImages=[];
  if(objectURL)URL.revokeObjectURL(objectURL);
  objectURL=null;
  $("part").onchange=null;
  $("explode").onclick=null;
}
async function select(index,level){
  const token=++serial,asset=catalog[index],id=asset.id;
  const switching=index!==selected||token===1;
  const current=switching?"":$("part").value;
  if(switching){selected=index;reset();$("explode").setAttribute("aria-pressed","false")}
  release();
  $("part").disabled=true;
  lod=level;if(!local)pressed("assets",id==="mobile"?0:selected);pressed("lod",lod);
  if(!local&&location.hash!=="#"+id)history.replaceState(null,"","#"+id);
  $("name").textContent=asset.name;
  $("source").src=$("png").href=local?local.sheet:(asset.source||id)+"/views.png";
  $("png").download=id+"-views.png";
  $("source").alt="Front, right, back and left views of the "+asset.name.toLowerCase();
  $("notes").textContent=local?local.notes[lod]:asset.note;
  if(id==="vendor"||id==="mobile"){
    const variant=document.createElement("a");
    variant.href=id==="mobile"?"#vendor":"#mobile";
    variant.textContent=id==="mobile"?"Compare the original (3 parts)":"Try the mobile version (6 parts)";
    $("notes").append(" ",variant);
  }
  const path=local?local.files[lod]:id+"/lod"+lod+".glb";
  $("download").href=path;$("download").download=id+"-lod"+lod+".glb";
  $("download").textContent="GLB · LOD"+lod+" ↓";
  $("loading").hidden=false;$("loading").textContent="Loading mesh…";
  canvas.style.visibility="hidden";
  for(const key of ["tris","verts","texture","bytes"])$(key).textContent="–";
  try{
    const res=await fetch(path);
    if(!res.ok)throw Error("GLB unavailable");
    const data=await res.arrayBuffer();
    const mesh=readGLB(data);
    const images=await Promise.all(mesh.maps.map(map=>createImageBitmap(map)));
    const dispose=()=>images.forEach(img=>img.close());
    if(token!==serial){dispose();return}
    activeImages=images;
    $("texture").textContent=images.map(img=>img.width).join(" + ")+" px";
    const picker=$("part");
    picker.replaceChildren(new Option("All parts ("+mesh.parts.length+")",""),
      ...mesh.parts.map(p=>new Option(p.name,p.name)));
    picker.value=current;
    picker.disabled=false;
    function show(){
      const i=picker.selectedIndex-1;
      const separate=$("explode");
      separate.disabled=i>=0||mesh.parts.length<2;
      if(separate.disabled)separate.setAttribute("aria-pressed","false");
      const geo=mesh.geometry(i,separate.getAttribute("aria-pressed")==="true");
      const file=i<0?null:isolate(data,i);
      if(objectURL)URL.revokeObjectURL(objectURL);
      objectURL=file?URL.createObjectURL(file):null;
      $("download").href=objectURL||path;
      $("download").download=id+(file?"-"+picker.value:"")+"-lod"+level+".glb";
      $("tris").textContent=number(geo.indices.length/3);
      $("verts").textContent=number(geo.pos.length/3);
      $("bytes").textContent=Math.round((file?file.size:data.byteLength)/1024)+" KiB";
      if(!gl){$("loading").textContent="WebGL 2 is unavailable. Download the GLB to inspect it.";return}
      if(!renderer)renderer=makeRenderer();
      renderer.upload(geo,images);draw();
      canvas.style.visibility="visible";$("loading").hidden=true;
    }
    $("explode").onclick=()=>{
      const button=$("explode");
      button.setAttribute("aria-pressed",String(button.getAttribute("aria-pressed")!=="true"));
      show();
    };
    picker.onchange=()=>{zoom=1;show()};
    show();
  }catch(error){
    if(token===serial)$("loading").textContent="Unable to display this model. Try another level or download the GLB.";
    console.error(error);
  }
}
document.querySelectorAll("#art button").forEach((button,i)=>{
  button.onclick=()=>{spin(false);yaw=-i*Math.PI/2;pitch=0;zoom=1;draw()};
});
if(!local)catalog.forEach((asset,i)=>{
  if(asset.source)return;
  const button=document.createElement("button");
  button.innerHTML='<svg viewBox="0 0 24 24" aria-hidden="true"><path d="'+asset.icon+'"/></svg>'+asset.category;
  button.onclick=()=>select(i,lod);$("assets").append(button);
});
Array.from($("modes").children).forEach((b,i)=>b.onclick=()=>{mode=i;pressed("modes",i);draw()});
Array.from($("lod").children).forEach((b,i)=>b.onclick=()=>select(selected,i));
$("spin").onclick=()=>spin(!frame);$("reset").onclick=()=>{mode=0;pressed("modes",0);reset()};
canvas.onpointerdown=e=>{canvas.setPointerCapture(e.pointerId);drag=[e.clientX,e.clientY];spin(false)};
canvas.onpointermove=e=>{
  if(!drag)return;
  orbit((e.clientX-drag[0])*.012,(e.clientY-drag[1])*.009);
  drag=[e.clientX,e.clientY];
};
canvas.onlostpointercapture=()=>drag=null;
canvas.onwheel=e=>{e.preventDefault();magnify(Math.exp(-.001*e.deltaY))};
canvas.onkeydown=e=>{
  if(e.key.startsWith("Arrow")){
    e.preventDefault();
    orbit(e.key==="ArrowLeft"?-.18:e.key==="ArrowRight"?.18:0,e.key==="ArrowUp"?-.12:e.key==="ArrowDown"?.12:0);
  }
  if(["+","=","-"].includes(e.key))magnify(e.key==="-"?.9:1.1);
};
window.addEventListener("resize",draw);
const initial=()=>select(Math.max(0,catalog.findIndex(a=>a.id===location.hash.slice(1))),0);
window.addEventListener("hashchange",initial);
initial();
