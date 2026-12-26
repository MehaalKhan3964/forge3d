"use strict";
// The gallery exporter writes one indexed, untransformed primitive per node.
// Keep only the selected mesh and its maps. The downloaded geometry stays in world space.
function isolate(data,index){
  const view=new DataView(data);
  const length=view.getUint32(12,true),start=28+length;
  const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,length)));
  const node=doc.nodes[index],mesh=doc.meshes[node.mesh],prim=mesh.primitives[0];
  const buffers=[],accessors=[],chunks=[];
  let bytes=0;
  function copy(i){
    const b=doc.bufferViews[i];
    chunks.push(new Uint8Array(data,start+b.byteOffset,b.byteLength));
    buffers.push({...b,byteOffset:bytes});
    const pad=(4-b.byteLength%4)%4;
    chunks.push(new Uint8Array(pad));bytes+=b.byteLength+pad;
    return buffers.length-1;
  }
  function attr(i){
    const a=doc.accessors[i];
    return accessors.push({...a,bufferView:copy(a.bufferView)})-1;
  }
  for(const key of Object.keys(prim.attributes))prim.attributes[key]=attr(prim.attributes[key]);
  prim.indices=attr(prim.indices);
  for(const img of doc.images)img.bufferView=copy(img.bufferView);
  doc.nodes=[{...node,mesh:0}];doc.meshes=[mesh];doc.scenes=[{nodes:[0]}];
  doc.accessors=accessors;doc.bufferViews=buffers;doc.buffers=[{byteLength:bytes}];
  const encoded=new TextEncoder().encode(JSON.stringify(doc));
  const json=new Uint8Array((encoded.length+3)&~3).fill(32);
  json.set(encoded);
  const header=new Uint32Array([0x46546c67,2,28+json.length+bytes,json.length,0x4e4f534a]);
  return new Blob([header,json,new Uint32Array([bytes,0x004e4942]),...chunks],{type:"model/gltf-binary"});
}

function readGLB(data){
  const view=new DataView(data);
  const word=i=>view.getUint32(i,true);
  if(word(0)!==0x46546c67||word(4)!==2||word(8)!==data.byteLength)throw Error("Invalid GLB");
  const doc=JSON.parse(new TextDecoder().decode(new Uint8Array(data,20,word(12))));
  const start=28+word(12);
  function attr(i,width){
    const a=doc.accessors[i],v=doc.bufferViews[a.bufferView];
    const array=a.componentType===5123?Uint16Array:Float32Array;
    return new array(data,start+(v.byteOffset||0)+(a.byteOffset||0),a.count*width);
  }
  const parts=doc.nodes.map(node=>{
    const prim=doc.meshes[node.mesh].primitives[0],attrs=prim.attributes;
    const {min,max}=doc.accessors[attrs.POSITION];
    return {name:node.name,min,max,pos:attr(attrs.POSITION,3),normals:attr(attrs.NORMAL,3),
      uv:attr(attrs.TEXCOORD_0,2),indices:attr(prim.indices,1)};
  });
  const maps=doc.images.map(img=>{
    const t=doc.bufferViews[img.bufferView];
    return new Blob([new Uint8Array(data,start+t.byteOffset,t.byteLength)],{type:img.mimeType});
  });
  function geometry(index,explode=false){
    const list=index<0?parts:[parts[index]];
    const min=[0,1,2].map(i=>Math.min(...list.map(p=>p.min[i])));
    const max=[0,1,2].map(i=>Math.max(...list.map(p=>p.max[i])));
    const offsets=list.map(p=>min.map((v,i)=>explode?(p.min[i]+p.max[i]-v-max[i])*.36:0));
    const lo=min.map((_,i)=>Math.min(...list.map((p,j)=>p.min[i]+offsets[j][i])));
    const hi=max.map((_,i)=>Math.max(...list.map((p,j)=>p.max[i]+offsets[j][i])));
    const scale=Math.max(...lo.map((v,i)=>hi[i]-v));
    const count=list.reduce((n,p)=>n+p.pos.length/3,0);
    if(count>65535)throw Error("Gallery vertex budget exceeded");
    const pos=new Float32Array(3*count),normals=new Float32Array(3*count),uv=new Float32Array(2*count);
    const indices=new Uint16Array(list.reduce((n,p)=>n+p.indices.length,0));
    let vertex=0,offset=0;
    for(const [j,p] of list.entries()){
      for(let k=0;k<p.pos.length;k++){
        const axis=k%3;
        pos[vertex*3+k]=(p.pos[k]+offsets[j][axis]-(hi[axis]+lo[axis])/2)/scale;
      }
      normals.set(p.normals,vertex*3);uv.set(p.uv,vertex*2);
      for(const i of p.indices)indices[offset++]=vertex+i;
      vertex+=p.pos.length/3;
    }
    return {pos,normals,uv,indices};
  }
  return {parts,maps,geometry};
}
