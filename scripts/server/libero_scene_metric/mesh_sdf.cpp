// Exact Euclidean point-to-convex-hull distance, with a triangle BVH.
// Compiled only in an immutable server run. No MuJoCo or simulator mutation.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
struct V {double x[3];double& operator[](int i){return x[i];}double operator[](int i)const{return x[i];}};
V operator+(V a,V b){return {{a[0]+b[0],a[1]+b[1],a[2]+b[2]}};}
V operator-(V a,V b){return {{a[0]-b[0],a[1]-b[1],a[2]-b[2]}};}
V operator*(V a,double t){return {{a[0]*t,a[1]*t,a[2]*t}};}
double dot(V a,V b){return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];}
double tri2(V p,const V* t){
 V a=t[0],b=t[1],c=t[2],ab=b-a,ac=c-a,ap=p-a;
 double d1=dot(ab,ap),d2=dot(ac,ap);if(d1<=0&&d2<=0)return dot(ap,ap);
 V bp=p-b;double d3=dot(ab,bp),d4=dot(ac,bp);if(d3>=0&&d4<=d3)return dot(bp,bp);
 double vc=d1*d4-d3*d2;if(vc<=0&&d1>=0&&d3<=0){V d=p-(a+ab*(d1/(d1-d3)));return dot(d,d);}
 V cp=p-c;double d5=dot(ab,cp),d6=dot(ac,cp);if(d6>=0&&d5<=d6)return dot(cp,cp);
 double vb=d5*d2-d1*d6;if(vb<=0&&d2>=0&&d6<=0){V d=p-(a+ac*(d2/(d2-d6)));return dot(d,d);}
 double va=d3*d6-d5*d4;if(va<=0&&d4-d3>=0&&d5-d6>=0){V d=p-(b+(c-b)*((d4-d3)/((d4-d3)+(d5-d6))));return dot(d,d);}
 double den=1/(va+vb+vc);V d=p-(a+ab*(vb*den)+ac*(vc*den));return dot(d,d);
}
struct Node{V lo,hi;int begin,end,left=-1,right=-1;};
struct Tree{
 const V* triangles;std::vector<int> order;std::vector<Node> nodes;
 Tree(const double* p,int n):triangles(reinterpret_cast<const V*>(p)),order(n){std::iota(order.begin(),order.end(),0);build(0,n);}
 int build(int a,int b){
  Node nd;nd.begin=a;nd.end=b;nd.lo={{INFINITY,INFINITY,INFINITY}};nd.hi={{-INFINITY,-INFINITY,-INFINITY}};
  for(int k=a;k<b;k++)for(int v=0;v<3;v++)for(int j=0;j<3;j++){double x=triangles[3*order[k]+v][j];nd.lo[j]=std::min(nd.lo[j],x);nd.hi[j]=std::max(nd.hi[j],x);}
  int id=nodes.size();nodes.push_back(nd);
  if(b-a>8){int axis=0;for(int j=1;j<3;j++)if(nd.hi[j]-nd.lo[j]>nd.hi[axis]-nd.lo[axis])axis=j;
   int mid=(a+b)/2;std::nth_element(order.begin()+a,order.begin()+mid,order.begin()+b,[&](int i,int k){double u=0,v=0;for(int j=0;j<3;j++){u+=triangles[3*i+j][axis];v+=triangles[3*k+j][axis];}return u<v;});
   int left=build(a,mid),right=build(mid,b);nodes[id].left=left;nodes[id].right=right;
  }return id;
 }
 double lower(V p,const Node& n)const{double d=0;for(int j=0;j<3;j++){double v=std::max(std::max(n.lo[j]-p[j],p[j]-n.hi[j]),0.);d+=v*v;}return d;}
 void query(int id,V p,double& best)const{const Node& n=nodes[id];if(lower(p,n)>=best)return;
  if(n.left<0){for(int k=n.begin;k<n.end;k++)best=std::min(best,tri2(p,triangles+3*order[k]));return;}
  int a=n.left,b=n.right;if(lower(p,nodes[a])>lower(p,nodes[b]))std::swap(a,b);query(a,p,best);query(b,p,best);
 }
};
extern "C" void convex_sdf(const double* points,long count,const double* triangles,int nt,const double* planes,int nf,double* out){
 Tree tree(triangles,nt);
 for(long i=0;i<count;i++){
  V p={{points[3*i],points[3*i+1],points[3*i+2]}};double maxplane=-INFINITY;bool inside=true;
  for(int j=0;j<nf;j++){const double* q=planes+4*j;double d=q[0]*p[0]+q[1]*p[1]+q[2]*p[2]+q[3];maxplane=std::max(maxplane,d);if(d>0){inside=false;break;}}
  if(inside){out[i]=maxplane;continue;}double best=INFINITY;tree.query(0,p,best);out[i]=std::sqrt(best);
 }
}
