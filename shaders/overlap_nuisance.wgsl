// Shared prepared-master-domain blur/gain. All fitting and trial selection stay GPU resident.
// theta = sigma, log(rho), power, axis_y, axis_x, offset_y, offset_x.
struct P { n:u32, px:u32, width:u32, grid_x:u32, mode:u32, coord:u32, phase:u32, seed:u32, step:f32, pad0:u32, k:u32, pad1:u32, mask:vec4<f32> }
struct State { sse:f32, initial_sse:f32, phase:f32, flags:f32, amplitude:vec4<f32>, single_sse:vec4<f32>, correlation:f32, condition:f32, best_single_sse:f32, trial_sse:f32 }
@group(0) @binding(0) var<uniform> p:P;
@group(0) @binding(1) var<storage,read_write> raw:array<f32>;
@group(0) @binding(2) var<storage,read_write> transformed:array<f32>;
@group(0) @binding(3) var<storage,read_write> mid:array<f32>;
// For the identity transfer, mean_blurred and gain bind centered pixels here.
@group(0) @binding(4) var<storage,read_write> blurred:array<f32>;
@group(0) @binding(5) var<storage,read_write> cells:array<f32>;
@group(0) @binding(6) var<storage,read_write> trial:array<State>;
@group(0) @binding(7) var<storage,read_write> best:array<State>;
@group(0) @binding(8) var<storage,read_write> main:array<State>;
@group(0) @binding(10) var<storage,read_write> bank:array<f32>;
@group(0) @binding(12) var<storage,read_write> theta_out:array<f32>;
@group(0) @binding(14) var<storage,read_write> norms_out:array<f32>;
@group(0) @binding(15) var<storage,read_write> centered:array<f32>;
// 196 f32 per cell: working/best/final/warm theta at 0/8/16/24;
// singleton theta at32; cachedSigma65; singleton SSE80; raw column validity84..87.
// Current-search coarse singleton seed snapshots90..117.
// Masked blurred means128..131; reserved zero anchors132..135.
// Actual masked raw medians136..139; mask count144. Recomputed per raw stage.
fn ci(b:u32,j:u32)->u32 { return b*196u+j; }
const STAGED_COLUMNS=4u;
fn bounded_theta(x:f32,j:u32)->f32 {
 let lower=array<f32,7>(0.0,-1.38629436,0.25,0.6,0.6,-0.15,-0.15);
 let upper=array<f32,7>(5.0,1.38629436,8.0,1.4,1.4,0.15,0.15);
 return clamp(x,lower[j],upper[j]);
}
fn identity(j:u32)->f32 { return select(0.0,1.0,j>=2u && j<=4u); }
fn column(j:u32)->u32 { return select(j,p.coord,p.mode==1u); }
fn source_index(b:u32,j:u32,i:u32)->u32 { return (column(j)*p.n+b)*p.px+i; }
fn image_id(w:vec3<u32>)->u32 { return w.y*p.grid_x+w.x; }
fn inside(i:u32)->bool { let d=vec2<f32>(f32(i/p.width),f32(i%p.width))-p.mask.xy; return p.mask.z<=0.0 || dot(d,d)<=p.mask.z; }
@compute @workgroup_size(1)
fn initialize(@builtin(workgroup_id) w:vec3<u32>) {
 let b=image_id(w); if(b>=p.n){return;}
 for(var j=0u;j<7u;j++){cells[ci(b,16u+j)]=identity(j);cells[ci(b,24u+j)]=identity(j);}
 for(var j=0u;j<4u;j++){cells[ci(b,80u+j)]=main[b].initial_sse;}
}
@compute @workgroup_size(1)
fn invalidate_sigma(@builtin(workgroup_id) w:vec3<u32>) {
 let b=image_id(w);if(b<p.n){cells[ci(b,65u)]=-1.0;}
}
@compute @workgroup_size(1)
fn stage_profile_seeds(@builtin(workgroup_id) w:vec3<u32>) {
 let b=image_id(w);if(b>=p.n){return;}
 for(var j=0u;j<7u;j++){cells[ci(b,24u+j)]=theta_out[b*35u+j];}
 for(var j=0u;j<28u;j++){
  let seed=theta_out[b*35u+7u+j];
  cells[ci(b,32u+j)]=seed;cells[ci(b,90u+j)]=seed;
 }
}
@compute @workgroup_size(1)
fn share_primary_theta(@builtin(workgroup_id) w:vec3<u32>) {
 let b=image_id(w);if(b>=p.n){return;}
 for(var col=1u;col<4u;col++){
  for(var i=0u;i<7u;i++){
   cells[ci(b,90u+col*7u+i)]=cells[ci(b,90u+i)];
   cells[ci(b,32u+col*7u+i)]=cells[ci(b,32u+i)];
  }
 }
}
// A raw column is valid when it is finite and not constant over the full image;
// the blurred masked design decides contrast and rank downstream.
var<workgroup> lo:array<f32,64>;var<workgroup> hi:array<f32,64>;var<workgroup> valid:array<u32,64>;
@compute @workgroup_size(64)
fn validate(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let b=image_id(w);if(b>=p.n){return;}
 for(var j=0u;j<select(STAGED_COLUMNS,1u,p.seed==1u);j++){
  var l=1e30;var h=-1e30;var ok=1u;
  for(var i=lane;i<p.px;i+=64u){
   let v=raw[(j*p.n+b)*p.px+i];
   if(!finite(v)){ok=0u;}
   l=min(l,v);h=max(h,v);
  }
  lo[lane]=l;hi[lane]=h;valid[lane]=ok;workgroupBarrier();
  for(var d=32u;d>0u;d>>=1u){if(lane<d){lo[lane]=min(lo[lane],lo[lane+d]);hi[lane]=max(hi[lane],hi[lane+d]);valid[lane]&=valid[lane+d];}workgroupBarrier();}
  if(lane==0u){cells[ci(b,84u+j)]=select(0.0,1.0,valid[0]>0u && hi[0]-lo[0]>1e-6*max(max(abs(lo[0]),abs(hi[0])),1e-30));}workgroupBarrier();
 }
}
@compute @workgroup_size(1)
fn reset_search(@builtin(workgroup_id) w:vec3<u32>){
 let b=image_id(w);if(b>=p.n){return;}
 var s:State;s.initial_sse=main[b].initial_sse;s.sse=1e30;s.trial_sse=1e30;s.phase=-1.0;s.flags=12.0;s.condition=bitcast<f32>(0x7fc00000u | (p.n&0x7fu));s.correlation=s.condition;best[b]=s;
 cells[ci(b,65u)]=-1.0;
 for(var j=0u;j<7u;j++){cells[ci(b,8u+j)]=identity(j);}
}
@compute @workgroup_size(1)
fn propose(@builtin(workgroup_id) w:vec3<u32>){
 let b=image_id(w);if(b>=p.n){return;}
 for(var j=0u;j<7u;j++){
  var x=identity(j);
  if(p.seed==1u){x=cells[ci(b,24u+j)];}
  if(p.seed==2u && j==1u){x=0.25;}
  if(p.seed==3u && j==1u){x=-0.25;}
  if(p.seed>=4u && p.seed<8u){
   x=cells[ci(b,90u+(p.seed-4u)*7u+j)];
  }
  if(p.seed==8u){x=cells[ci(b,8u+j)];if(j==p.coord){x+=p.step;}}
  if(p.seed>=9u && p.seed<=12u){
   x=cells[ci(b,32u+(p.seed-9u)*7u+j)];
  }
  cells[ci(b,j)]=bounded_theta(x,j);
 }
 var s:State;s.initial_sse=main[b].initial_sse;s.sse=s.initial_sse;s.trial_sse=1e30;trial[b]=s;
}
// Same separable Gaussian and truncated-edge renormalization as prep.wgsl;
// sigma is per cell here. Reuse blurred values throughout same-sigma gain trials.
@compute @workgroup_size(256)
fn blur_rows(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let tid=(w.y*p.grid_x+w.x)*256u+lane;if(tid>=STAGED_COLUMNS*p.n*p.px){return;}
 let j=tid/(p.n*p.px);let b=(tid/p.px)%p.n;let i=tid%p.px;
 let k=select(p.k,1u,p.mode==1u);if(j>=k){return;}
 let sigma=cells[ci(b,0u)];if(sigma==cells[ci(b,65u)]){return;}
 if(sigma==0.0){mid[tid]=raw[source_index(b,j,i)];return;}
 let col=i32(i%p.width);let line=source_index(b,j,i)-u32(col);let radius=i32(ceil(3.0*sigma));var acc=0.0;var total=0.0;
 for(var d=-radius;d<=radius;d++){let c=col+d;if(c<0||c>=i32(p.width)){continue;}let weight=exp(-f32(d*d)/(2.0*sigma*sigma));acc+=weight*raw[line+u32(c)];total+=weight;}
 mid[tid]=acc/total;
}
@compute @workgroup_size(256)
fn blur_cols(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let tid=(w.y*p.grid_x+w.x)*256u+lane;if(tid>=STAGED_COLUMNS*p.n*p.px){return;}
 let j=tid/(p.n*p.px);let b=(tid/p.px)%p.n;let i=tid%p.px;
 let k=select(p.k,1u,p.mode==1u);if(j>=k){return;}
 let sigma=cells[ci(b,0u)];if(sigma==cells[ci(b,65u)]){return;}
 if(sigma==0.0){blurred[tid]=mid[tid];return;}
 let row=i32(i/p.width);let height=p.px/p.width;let radius=i32(ceil(3.0*sigma));var acc=0.0;var total=0.0;
 for(var d=-radius;d<=radius;d++){let r=row+d;if(r<0||r>=i32(height)){continue;}let weight=exp(-f32(d*d)/(2.0*sigma*sigma));acc+=weight*mid[u32(i32(tid)+d*i32(p.width))];total+=weight;}
 blurred[tid]=acc/total;
}
@compute @workgroup_size(1)
fn cache_sigma(@builtin(workgroup_id) w:vec3<u32>){let b=image_id(w);if(b<p.n){cells[ci(b,65u)]=cells[ci(b,0u)];}}
fn center_contrast(value:f32,b:u32,j:u32)->f32 {
 return (value-cells[ci(b,132u+j)])-cells[ci(b,128u+j)];
}
@compute @workgroup_size(256)
fn gain(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let tid=(w.y*p.grid_x+w.x)*256u+lane;if(tid>=STAGED_COLUMNS*p.n*p.px){return;}
 let j=tid/(p.n*p.px);let b=(tid/p.px)%p.n;let i=tid%p.px;let k=select(p.k,1u,p.mode==1u);
 if(j>=k){transformed[tid]=0.0;return;}
 let col=column(j);if(cells[ci(b,84u+col)]<0.5){transformed[tid]=0.0;return;}
 if(p.seed==1u){transformed[tid]=center_contrast(blurred[tid],b,j);return;}
 let h=f32(p.px/p.width);let ww=f32(p.width);let y=(f32(i/p.width)-(h*0.5+cells[ci(b,5u)]*h))/(cells[ci(b,3u)]*h*0.5);let x=(f32(i%p.width)-(ww*0.5+cells[ci(b,6u)]*ww))/(cells[ci(b,4u)]*ww*0.5);
 let shape=pow(max(1.0-sqrt(x*x+y*y),0.0),cells[ci(b,2u)]);let delta=exp(cells[ci(b,1u)])-1.0;
 transformed[tid]=(1.0+delta*shape)*center_contrast(blurred[tid],b,j);
}
var<workgroup> keep:u32;
@compute @workgroup_size(64)
fn retain(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let b=image_id(w);if(b>=p.n){return;}
 let s=trial[b];
 if(lane==0u){
  keep=select(0u,1u,s.sse>=0.0 && s.sse<best[b].sse && (u32(s.flags)&8u)==0u);
  // Keep identity-design assessment if every optimized joint trial fails rank.
  if(p.seed==0u && (u32(s.flags)&8u)!=0u){best[b].condition=s.condition;best[b].correlation=s.correlation;best[b].flags=s.flags;}
 }
 workgroupBarrier();if(keep==0u){return;}
 if(lane==0u){best[b]=s;for(var j=0u;j<7u;j++){cells[ci(b,8u+j)]=cells[ci(b,j)];}}
 // Retain transformed best-bank; its raw counterpart stays unchanged.
 let k=select(p.k,1u,p.mode==1u);
 for(var j=0u;j<k;j++){for(var i=lane;i<p.px;i+=64u){let ix=(j*p.n+b)*p.px+i;bank[ix]=transformed[ix];}}
}
// Preserve the coarse seed before fine singleton polishing changes its theta.
// Every supported pose keeps its own snapshot.
@compute @workgroup_size(1)
fn save_coarse_single(@builtin(workgroup_id) w:vec3<u32>){
 let b=image_id(w);if(b>=p.n){return;}
 for(var j=0u;j<7u;j++){cells[ci(b,90u+p.coord*7u+j)]=cells[ci(b,8u+j)];}
}
@compute @workgroup_size(1)
fn read_theta(@builtin(workgroup_id) w:vec3<u32>){let b=image_id(w);if(b<p.n){for(var j=0u;j<7u;j++){theta_out[b*7u+j]=cells[ci(b,select(16u,8u,p.mode==1u)+j)];}}}
@compute @workgroup_size(1)
fn store_fixed_single(@builtin(workgroup_id) w:vec3<u32>){
 let b=image_id(w);if(b>=p.n){return;}cells[ci(b,80u+p.coord)]=min(best[b].sse,best[b].initial_sse);
 for(var j=0u;j<7u;j++){cells[ci(b,32u+p.coord*7u+j)]=cells[ci(b,8u+j)];}
}
@compute @workgroup_size(1)
fn finish_fixed(@builtin(workgroup_id) w:vec3<u32>){
 let b=image_id(w);if(b>=p.n){return;}
 if(main[b].initial_sse<=1e-12){for(var j=0u;j<7u;j++){cells[ci(b,16u+j)]=identity(j);}return;}
 var s=best[b];s.single_sse=vec4<f32>(s.initial_sse);s.best_single_sse=s.initial_sse;
 let joint_valid=s.sse<1e20 && (u32(s.flags)&8u)==0u;
 for(var j=0u;j<p.k;j++){
  s.single_sse[j]=cells[ci(b,80u+j)];
  if(joint_valid){
   s.single_sse[j]=min(s.single_sse[j],best[b].single_sse[j]);
   if(p.k==1u){s.single_sse[j]=s.sse;}
  }
  s.best_single_sse=min(s.best_single_sse,s.single_sse[j]);
 }
 if(!(s.sse<1e20)){let nan=bitcast<f32>(0x7fc00000u | (p.n&0x7fu));s.sse=nan;s.amplitude=vec4<f32>(nan);s.flags=f32(u32(s.flags)|8u);}
 main[b]=s;for(var j=0u;j<7u;j++){cells[ci(b,16u+j)]=cells[ci(b,8u+j)];}
}


// Full-image blur first, then mask-domain centering before gain. No H after G.
var<workgroup> sums:array<vec2<f32>,256>;
@compute @workgroup_size(256)
fn mean_blurred(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let b=image_id(w);if(b>=p.n){return;}
 let k=select(p.k,1u,p.mode==1u);
 for(var j=0u;j<STAGED_COLUMNS;j++){
  var bins:array<f32,8>;var count=0.0;
  for(var c=0u;c<8u;c++){bins[c]=0.0;}
  for(var i=lane;i<p.px;i+=256u){if(j<k && inside(i)){
   bins[(i/256u)&7u]+=blurred[(j*p.n+b)*p.px+i];count+=1.0;
  }}
  let total=((bins[0]+bins[1])+(bins[2]+bins[3]))+((bins[4]+bins[5])+(bins[6]+bins[7]));
  sums[lane]=vec2<f32>(total,count);workgroupBarrier();
  for(var d=128u;d>0u;d>>=1u){if(lane<d){sums[lane]+=sums[lane+d];}workgroupBarrier();}
  if(lane==0u){cells[ci(b,128u+j)]=sums[0].x/max(sums[0].y,1.0);cells[ci(b,132u+j)]=0.0;}workgroupBarrier();
 }
}
@compute @workgroup_size(1)
fn prepare_final(@builtin(workgroup_id) w:vec3<u32>){
 let b=image_id(w);if(b>=p.n){return;}
 for(var j=0u;j<7u;j++){cells[ci(b,j)]=cells[ci(b,16u+j)];}cells[ci(b,65u)]=-1.0;
}
// Same two-pass masked reduction and 256-lane order as Prep.normalize, but
// preserve the norm before normalization. Output is cell-major, four slots.
@compute @workgroup_size(256)
fn component_norms(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let b=image_id(w);if(b>=p.n){return;}
 let nan=bitcast<f32>(0x7fc00000u | (p.n&0x7fu));
 for(var j=0u;j<4u;j++){
  var acc=vec2<f32>(0.0);
  if(j<p.k){for(var i=lane;i<p.px;i+=256u){if(inside(i)){acc+=vec2<f32>(transformed[(j*p.n+b)*p.px+i],1.0);}}}
  sums[lane]=acc;workgroupBarrier();
  for(var d=128u;d>0u;d>>=1u){if(lane<d){sums[lane]+=sums[lane+d];}workgroupBarrier();}
  let mean=sums[0].x/max(sums[0].y,1.0);workgroupBarrier();
  var ss=0.0;
  if(j<p.k){for(var i=lane;i<p.px;i+=256u){if(inside(i)){let v=transformed[(j*p.n+b)*p.px+i]-mean;ss+=v*v;}}}
  sums[lane]=vec2<f32>(ss,0.0);workgroupBarrier();
  for(var d=128u;d>0u;d>>=1u){if(lane<d){sums[lane]+=sums[lane+d];}workgroupBarrier();}
  if(lane==0u){let norm=sqrt(sums[0].x);norms_out[b*4u+j]=select(nan,norm,j<p.k && norm>1e-15 && norm<1e30);}workgroupBarrier();
 }
}

// Numerically precondition the complete source image before the linear,
// constant-preserving Gaussian. This is not detector masking or background H.
// Original raw references remain unchanged in their declared units.
@compute @workgroup_size(256)
fn center_raw(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let tid=(w.y*p.grid_x+w.x)*256u+lane;if(tid>=select(STAGED_COLUMNS,1u,p.seed==1u)*p.n*p.px){return;}
 let image=tid/p.px;let j=image/p.n;let b=image%p.n;
 centered[tid]=raw[tid]-cells[ci(b,136u+j)];
}

fn finite(v:f32)->bool { return (bitcast<u32>(v)&0x7f800000u)!=0x7f800000u; }
fn ordered_key(v:f32)->u32 { let bits=bitcast<u32>(v);return select(bits^0x80000000u,~bits,(bits&0x80000000u)!=0u); }
fn ordered_value(key:u32)->f32 { return bitcast<f32>(select(~key,key^0x80000000u,(key&0x80000000u)!=0u)); }
var<workgroup> radix_bins:array<atomic<u32>,256>;
var<workgroup> radix_count:atomic<u32>;
var<workgroup> radix_prefix:u32;
var<workgroup> radix_mask:u32;
var<workgroup> radix_rank:u32;
// Actual upper masked median, selected exactly by four 8-bit radix passes over
// ordered finite f32 keys. Every barrier/column/pass is workgroup-uniform.
// Anchor selection is stage-only; no spatial H or outside-mask zeroing occurs.
@compute @workgroup_size(256)
fn raw_median(@builtin(workgroup_id) w:vec3<u32>,@builtin(local_invocation_index) lane:u32){
 let b=image_id(w);if(b>=p.n){return;}
 for(var j=0u;j<select(STAGED_COLUMNS,1u,p.seed==1u);j++){
  if(lane==0u){atomicStore(&radix_count,0u);radix_prefix=0u;radix_mask=0u;}
  workgroupBarrier();
  var count=0u;
  for(var i=lane;i<p.px;i+=256u){let v=raw[(j*p.n+b)*p.px+i];if(inside(i)&&finite(v)){count++;}}
  atomicAdd(&radix_count,count);workgroupBarrier();
  if(lane==0u){radix_rank=atomicLoad(&radix_count)/2u;}
  workgroupBarrier();
  for(var digit=0u;digit<4u;digit++){
   let shift=24u-8u*digit;atomicStore(&radix_bins[lane],0u);workgroupBarrier();
   for(var i=lane;i<p.px;i+=256u){
    let v=raw[(j*p.n+b)*p.px+i];let key=ordered_key(v);
    if(inside(i)&&finite(v)&&(key&radix_mask)==radix_prefix){atomicAdd(&radix_bins[(key>>shift)&255u],1u);}
   }
   workgroupBarrier();
   if(lane==0u){
    var before=0u;var chosen=0u;
    for(var bin=0u;bin<256u;bin++){
     let n=atomicLoad(&radix_bins[bin]);
     if(radix_rank<before+n){chosen=bin;radix_rank-=before;break;}
     before+=n;
    }
    radix_prefix|=chosen<<shift;radix_mask|=255u<<shift;
   }
   workgroupBarrier();
  }
  if(lane==0u){
   let n=atomicLoad(&radix_count);
   cells[ci(b,136u+j)]=select(0.0,ordered_value(radix_prefix),n>1u);
   cells[ci(b,144u)]=f32(n);
   if(n<=1u){cells[ci(b,84u+j)]=0.0;}
  }
  workgroupBarrier();
 }
}

