/* Normal order. Every candidate is an index into the server's registered
   catalog. This module has no access to card identities or a primality test.
   The Python wrapper serializes calls on its worker, never two simultaneously.
*/
#include <stdint.h>
#include <stddef.h>
// Freestanding build. The module only needs these two memory operations.
void *memset(void *p, int c, size_t n){unsigned char *q=p; while(n--)*q++=(unsigned char)c;return p;}
void *memcpy(void *p,const void *a,size_t n){unsigned char *q=p;const unsigned char *s=a; while(n--)*q++=*s++;return p;}

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif
typedef uint64_t Hand;
typedef struct { Hand need; int w, v, strength, used, special, id; } Form;
#define MAXN 40000
#define NW 26
#define HASH (1u<<20)
#define MAXMATCH 17000
#define HI 0x88888888888888ULL
#define UNIT(i) (1ULL<<(4*(i)))
#define CNT(h,i) ((int)(((h)>>(4*(i)))&15))
#define WILD(h) CNT(h,0)
#define IMPOSSIBLE (~0ULL)
#define MAXS 65
static Form t[MAXN];
static int count, begin[NW+1], end[NW+1];
static Hand keys[HASH];
static int win[HASH];
static unsigned slot(Hand k) {
    return (unsigned)((k*11400714819323198485ULL)>>44);
}
static inline int final(Hand h) {
    unsigned i=slot(h);
    while (keys[i] && keys[i]!=h) i=(i+1)&(HASH-1);
    return win[i];
}
static int add(Hand h,int id) {
    if ((h&HI) || WILD(h)>2) return 0;
    for(int j=1;j<14;j++) if (CNT(h,j)>4) return 0;
    unsigned i=slot(h);
    while(keys[i] && keys[i]!=h) i=(i+1)&(HASH-1);
    if(keys[i])return 0;
    keys[i]=h;win[i]=id;
    return 1;
}
API int init(Form *data,int n) {
    if(n<1||n>=MAXN)return -1;
    memset(begin,0,sizeof(begin));memset(end,0,sizeof(end));
    memset(keys,0,sizeof(keys));memset(win,0,sizeof(win));
    count=n;int out=0;
    for(int j=1;j<=n;j++) {
        t[j]=data[j-1];
        Form m=t[j];int w=m.w;
        if(w<1||w>=NW||m.id!=j||(m.need&HI)) return -2;
        if(!begin[w])begin[w]=j;
        end[w]=j+1;
        Hand h=m.need;
        out+=add(h,j);
        if (WILD(h)<2) for(int a=1;a<14;a++)if(CNT(h,a)){
            Hand g=h-UNIT(a)+1;
            out+=add(g,j);
            if (!WILD(h)) for(int b=a;b<14;b++)if(CNT(g,b))
                out+=add(g-UNIT(b)+1,j);
        }
        if(out>HASH*8/10)return -3;
    }
    return out;
}
/* Return the exact physical cost, taking a natural card whenever possible. */
static inline Hand cost(Hand h,Hand n) {
    Hand d=(h|HI)-n, absent=HI&~d;
    if(!absent)return n;
    if (absent&8 || WILD(h)<=WILD(n))return IMPOSSIBLE;
    Hand missing=absent>>3;
    if(!(absent&(absent-1))) {
        if ((d&missing)==missing && (d&(missing*6))==missing*6)
            return n-missing+1;
        if (WILD(h)-WILD(n)==2 && (d&(missing*7))==missing*6)
            return n-2*missing+2;
    } else if(WILD(h)-WILD(n)==2 && !((absent&(absent-1))&((absent&(absent-1))-1))
           && (d&(missing*7))==missing*7) return n-missing+2;
    return IMPOSSIBLE;
}
static inline int nc(Hand h){
    return __builtin_popcountll(h&0x11111111111111ULL)+2*__builtin_popcountll(h&0x22222222222222ULL)+4*__builtin_popcountll(h&0x44444444444444ULL);
}
API int exact(Hand h){return final(h);}
API Hand testcost(Hand h,Hand n){return cost(h,n);}
static inline int power(int id){return t[id].special==1?1000000:t[id].v;}
static int ceiling(Hand h,int width,int cap) {
    if (width==1 && WILD(h))return 1000000;
    if (width>cap)return 0;
    for(int i=begin[width];i<end[width];i++)
        if(t[i].used<=cap && cost(h,t[i].need)!=IMPOSSIBLE)return power(i);
    return 0;
}
API int highest(Hand h,int width){return ceiling(h,width,54);}
static inline int kx(Hand h){return WILD(h)+CNT(h,13);}
static inline int faces(Hand h){return kx(h)+CNT(h,10)+CNT(h,11)+CNT(h,12);}
static inline int odd(Hand h){return CNT(h,1)+CNT(h,3)+CNT(h,7)+CNT(h,9)+CNT(h,11)+CNT(h,13);}
static inline int mini(int a,int b){return a<b?a:b;}
static inline int maxi(int a,int b){return a>b?a:b;}


typedef struct { Hand need; int id, safe, force, q, ready; } Move;
typedef struct {
    int id[12], n, score, tag, safe, force, nodes, tests, maxrisk, k, dd, top, opp, alt;
} Plan;
typedef struct {
    int fw,fv,opp,stock,mode,nworld;
    Hand start,opp_pool;
    Move m[MAXMATCH];
    int idx[NW+1], nm;
    int limits[NW][MAXS], upper[NW];
    int cuts[2], control[256],ncontrol,attack,defend;
    int order[12],limit;
    Plan best;
} Game;
static inline int allowed(Game *g,int id){
    return !g->fw || (t[id].w==g->fw && power(id)>g->fv);
}
static int prepare(Game *g,Hand *worlds) {
    int n=g->nworld;
    for(int w=1;w<NW;w++){
        int cap=g->opp+1;
        g->upper[w]=ceiling(g->opp_pool,w,cap);
        for(int k=0;k<n;k++)g->limits[w][k]=ceiling(worlds[k],w,cap);
    }
    g->cuts[0]=g->cuts[1]=-1;
    for(int w=1;w<NW;w++){
        int nt=0;
        g->idx[w]=g->nm;
        Hand prev=0;
        for(int id=begin[w];id<end[w];id++){
            Form f=t[id];Hand a=cost(g->start,f.need);
            if(a==IMPOSSIBLE||f.special==3)continue;
            if(prev==f.need && !f.special)continue;
            prev=f.need;
            int safe=0,force=0;
            if(f.special==1||f.special==2) {
                force=1;safe=1000;
                g->cuts[f.special-1]=g->nm;
            } else {
                for(int i=0;i<n;i++)safe+=f.v>=g->limits[w][i];
                safe=safe*1000/n;
                force=(f.v>=g->upper[w]);
            }
            int q=f.strength;
            int j=g->nm++;
            if(g->nm>=MAXMATCH)return 0;
            g->m[j]=(Move){a,id,safe,force,q,0};
            if((safe>=150 || force) && (nt<13 || f.special) && g->ncontrol<254){
                int duplicate=0;
                for(int z=g->ncontrol-1;z>=0;z--){
                    Move x=g->m[g->control[z]];
                    if(t[x.id].w!=w)break;
                    if(x.need==a && !f.special){duplicate=1;break;}
                }
                if(!duplicate){
                    g->control[g->ncontrol++]=j;
                    nt++;
                }
            }
        }
    }
    g->idx[NW]=g->nm;
    return 1;
}

#define MAXPLANS 160
static Plan result[MAXN];
static int used[MAXN],usedn;
static void note(int first,Plan *p){
    if(!result[first].n)used[usedn++]=first;
    result[first]=*p;
}
static void reset(void){
    for(int j=0;j<usedn;j++)result[used[j]].n=0;
    usedn=0;
}
API int bestplans(Plan *out,int max,int floor){
    int n=0;
    for(int j=0;j<usedn;j++){
        Plan *p=&result[used[j]];
        if(p->score<floor || (n==max && out[n-1].score>=p->score))continue;
        int k=n;
        while(k>0 && out[k-1].score<p->score){
            if(k<max)out[k]=out[k-1];
            k--;
        }
        out[k]=*p;
        if(n<max)n++;
    }
    return n;
}

static inline void offer(Game *g,int depth,int a,int b,int c,int d,int s,int tag,int safe,int force){
    if(s<=0 || (!depth&&(!a||!allowed(g,a))))return;
    int id=depth?g->order[0]:a;
    if(result[id].n && result[id].score>=s)return;
    Plan temp={0};
    int i=0;
    for(;i<depth;i++) temp.id[i]=g->order[i];
    if(a)temp.id[i++]=a;
    if(b)temp.id[i++]=b;
    if(c)temp.id[i++]=c;
    if(d)temp.id[i++]=d;
    temp.n=i;temp.score=s;temp.tag=tag;
    temp.safe=safe;temp.force=force;
    note(id,&temp);
    if(s>g->best.score){
        int nodes=g->best.nodes,tests=g->best.tests;
        g->best=temp;g->best.nodes=nodes;g->best.tests=tests;
    }
}
/* Lead L, then T (or M, T), then end. A counter can be played in
   response or after a pass. The middle-stage risk is separate from
   the chance that the last control itself can be covered. */
static void combos(Game *g, Hand h, int depth,int penalty,int full) {
    if(h==0||g->best.nodes++>=g->limit)return;
    if(depth && g->best.score>=12300-penalty)return;
    if(depth){
        int e=final(h);
        if(e){
            offer(g,depth,e,0,0,0,12200-penalty,2,1000,1);
            return;
        }
    }
    int n=nc(h);
    int root=depth==0,field=root?g->fw:0;
    int top=(field?field+1:NW);
    for(int w=field?field:1;w<top;w++){
        if(w>n)break;
        for(int i=g->idx[w];i<g->idx[w+1];i++) {
            Move a=g->m[i];int id=a.id;
            if(field && !allowed(g,id))continue;
            Hand need=root?a.need:cost(h,t[id].need);
            if(need==IMPOSSIBLE)continue;
            Hand left=h-need;
            if(!left) {
                offer(g,depth,id,0,0,0,root?15000:12200-penalty,1,1000,1);
                return;
            }
            int e=final(left);
            if(e){
                int s=a.force?12200:4300+6*a.safe;
                if(!a.force) {
                    s+=mini(460,a.q/2)+mini(350,w*30);
                    if(g->attack && !field)s+=500;
                    if(field && a.safe<300)s-=750;
                }
                offer(g,depth,id,e,0,0,s-penalty,2,a.safe,a.force);
            }
        }
    }
    if(depth && g->best.score>=12150-penalty)return;
    int nseen=0;
    for(int p=0;p<g->ncontrol;p++) {
        Move a=g->m[g->control[p]];
        int id=a.id,w=t[id].w;
        Hand need=root?a.need:cost(h,t[id].need);
        if (need==IMPOSSIBLE||t[id].used>=n)continue;
        Hand rest=h-need;
        if((!field||field==w) && n>=w+t[id].used && t[id].special!=2 && (!field||allowed(g,id))) {
            int mids=0;
            for(int j=g->idx[w]; j<g->idx[w+1];j++){
                Move b=g->m[j];int mid=b.id;
                if (power(mid)>=power(id)||t[mid].special||t[mid].strength<0|| (field&&!allowed(g,mid)))continue;
                Hand use=cost(rest,t[mid].need);
                if(use==IMPOSSIBLE || cost(h,t[mid].need)!=use)continue;
                Hand left=rest-use;
                int e=final(left);
                if(e || !left){
                    int strict=(t[id].special==2||power(id)>g->upper[w]);
                    int s=(strict?11900:(a.force?9150:4550+5*a.safe))
                        +mini(120,b.q/4)+b.safe/8+(w>=3?35:0);
                    if(t[id].special==1 && g->opp<=3)s-=1800;
                    if(t[mid].strength<0)s-=450;
                    if(g->opp>10 && t[mid].used>w)s-=mini(380,(t[mid].used-w)*38);
                    if(g->opp<=w+1 && b.safe<950)s-=1500;
                    offer(g,depth,mid,id,e,0,s-penalty,3,a.safe,a.force);
                }
                if(!full||++mids>110||a.safe<400||n<3*w+1||t[id].special||(depth&&g->best.score>=11600-penalty))continue;
                for(int z=j+1;z<g->idx[w+1];z++){
                    if(++g->best.tests>1500000)return;
                    Move c=g->m[z];int lead=c.id;
                    if (power(lead)>=power(mid)||t[lead].special||t[lead].strength<0 || (field && !allowed(g,lead)))continue;
                    Hand low=cost(left,t[lead].need);
                    if(low==IMPOSSIBLE || cost(h,t[lead].need)!=low)continue;
                    int finish=final(left-low);
                    if(!finish && left!=low)continue;
                    int s=4300+3*a.safe+2*b.safe+mini(1700,b.q*2)+mini(260,c.q/3)
                        +a.force*300 +mini(300,w*50);
                    s-=kx(low)*150+WILD(low)*110;
                    if(t[id].v==g->upper[w])s-=1250;
                    if(w==2 || w==1)s-=2200;
                    if(w==4 && b.q>=600)s+=850;
                    if(g->defend)s-=400;
                    if(g->attack)s+=350;
                    if(g->opp<=w*2+1 && b.safe<650)s-=1600;
                    offer(g,depth,lead,mid,id,finish,s-penalty,4,a.safe,a.force);
                    break;
                }
            }
        }
        if(depth>=(full?4:2) || (field && !allowed(g,id)))continue;
        if(depth>0 && a.safe<810)continue;
        if(!a.force && (a.safe<420 || nseen>9 || depth>1))continue;
        if(depth && nseen>15)continue;
        nseen++;
        int fee=a.force?95:(1300+4*(1000-a.safe));
        if(depth && g->best.score>=12200-penalty-fee)continue;
        g->order[depth]=id;
        combos(g,rest,depth+1,penalty+fee,full&&t[id].special&&depth<2);
        if(g->best.nodes>g->limit||g->best.tests>1500000)return;
    }
}


/* Fallback if there is no complete partition. A high lead is preferred if
   it wins the field or the remaining hand can cover the likely response.
   A low exchange is cheap only if it keeps K and X available. */
static void fallback(Game *g){
    int n=nc(g->start);
    for(int i=0;i<g->nm;i++){
        Move a=g->m[i];int id=a.id,w=t[id].w;
        if(!allowed(g,id))continue;
        Hand rest=g->start-a.need;
        int k=kx(a.need),j=WILD(a.need);
        int spare=faces(a.need)-k;
        int rem=nc(rest);
        int width=w, size=t[id].used,force=a.force,safe=a.safe;
        int trump=0,guard=0,resource=0;
        for(int p=0;p<g->ncontrol;p++){
            Move b=g->m[g->control[p]];
            if(t[b.id].special)continue;
            if(cost(rest,t[b.id].need)==IMPOSSIBLE)continue;
            int rate=b.safe+150*b.force;
            resource=maxi(resource,rate);
            if(w==t[b.id].w && power(b.id)>power(id)&&rate>guard){
                guard=rate;trump=b.id;
            }
        }
        int pressure=mini(1150,a.q);
        int cut=t[id].special;
        int immediate=force?1170:safe;
        int reply=g->fw!=0;
        int grade=mini(size,16)*(reply?121:135)+immediate*(reply?2:1)
                +pressure/3+resource/2 -k*(reply?375:490)-j*340
                -(spare*110)+mini(7,odd(rest))*35;
        if(guard>immediate && !cut){
            grade+=(guard-immediate)*(reply?1:2);
            if(guard>=1000 && k==0)grade+=330;
        }
        if(cut) grade-=j?1480:360;
        if (!cut && g->defend && reply)grade+=immediate-350;
        if (g->attack && !reply)grade+=size*45;
        if (t[id].strength<0 && !cut)grade-=2600;
        if (n<12 || g->opp<9){
            grade+=immediate+size*60;
            if(g->opp<=w+1&&g->opp>=w)grade+=immediate;
        }
        if(g->opp+1<w)grade+=450;
        if(g->opp==w && immediate<600)grade-=460;
        if(!odd(rest)&&!WILD(rest))grade-=370;
        if(rem<=3 && !final(rest))grade-=1100;
        if(!rest)grade=14999;
        if (grade>0) {
            offer(g,0,id,trump,0,0,grade,5,safe,force);
            if(result[id].tag==5)result[id].alt=guard; if(g->best.id[0]==id)g->best.alt=guard;
        }
    }
}

/* A weak lead need not match the width of our subsequent control.
   Consider L,C,F and L,M,C,F. If C does not cover L this is only
   a pass threat. Distinguish this below, even with a dominating C. */
static void bridge(Game *g){
    Hand h=g->start;
    int n=nc(h), field=g->fw;
    int cap=0,seen=0;
    if(n<6||g->best.score>=12200)return;
    int lo=field?g->idx[field]:0,hi=field?g->idx[field+1]:g->nm;
    int tight=(g->mode&2), bait=g->mode&1;
    for(int z=0;z<g->ncontrol;z++){
        Move a=g->m[g->control[z]];int id=a.id,w=t[id].w;
        if(a.safe<250||n<=t[id].used+1)continue;
        Hand rest=h-a.need;
        int frag=a.force?0:1500+3*(1000-a.safe);
        if(!a.force && seen++>18)continue;
        for(int j=lo;j<hi;j++){
            Move l=g->m[j];int k=l.id,b=t[k].w;
            if(t[k].special || !allowed(g,k) || l.q<0 || (w==b && power(k)<power(id)))continue;
            // A natural for a joker in the control cannot become unavailable
            // unless the low play spends it, so rebind C to the residual.
            Hand r=h-l.need,c=cost(r,t[id].need);
            if(c==IMPOSSIBLE)continue;
            int e=final(r-c);
            if(!e && r!=c)continue;
            int s=8250+mini(850,l.q)+mini(b*45,480)+2*l.safe+400*bait-frag;
            if(l.safe>=1000&&l.force&&a.force)s=12030;
            if(g->opp<12 && l.safe<800)s-=1700;
            if(b<=2 && l.safe<800)s-=550;
            if(field && !l.safe)s-=1300;
            if(tight && l.safe<500)s-=600;
            if(kx(l.need))s-=kx(l.need)*170;
            if(!e)s+=800;
            if(field && g->opp>=12)s+=650;
            if(g->mode&1024){
                if(kx(l.need)>0)s+=500;
                if(a.force && b>=5)s+=300;
                if(b>=9 && a.force)s+=520;
            }
            offer(g,0,k,id,e,0,s,6,l.safe,l.force);
        }
        if(!a.force || t[id].special || g->best.score>11500 || n<w*2+4)continue;
        if(power(id)<=g->upper[w])continue;
        int mcount=0;
        for(int j=g->idx[w];j<g->idx[w+1];j++){
            Move mid=g->m[j];int m=mid.id;
            if(t[m].special || power(m)>=power(id)||mid.q<0)continue;
            Hand used=cost(rest,t[m].need);
            if(used==IMPOSSIBLE||used!=mid.need)continue;
            if(++mcount>80)break;
            Hand left=rest-used;
            for(int k=lo;k<hi;k++){
                if(++cap>500000)return;
                Move l=g->m[k];int low=l.id;
                if(t[low].special || !allowed(g,low) || l.q<0 || t[low].w==w)continue;
                Hand costl=cost(left,t[low].need);
                if(costl==IMPOSSIBLE || costl!=l.need)continue;
                int e=final(left-costl);
                if(!e)continue;
                int s=7540+mini(610,l.q)+mini(420,mid.q)+mini(360,t[low].w*48)+2*l.safe+500*bait;
                if(field && !l.safe)s-=1100;
                if(tight && l.safe<500)s-=600;
                if(g->opp<14)s-=1400;
                if(kx(costl))s-=kx(costl)*210;
                if((g->mode&1024) && kx(costl)>0 && t[low].w>=4)s+=950;
                offer(g,0,low,m,id,e,s,7,l.safe,l.force);
            }
        }
    }
}
/* Expose the leading ordinary answers and preserve an explicit option to
   challenge the middle before spending a turn on the public stock. */
API int counters(Hand hand,int w,int above,int *out,int lim) {
    if (w<1||w>=NW)return 0;
    int n=0;
    for(int j=begin[w];j<end[w];j++){
        if((power(j)<=above)||t[j].special==3)continue;
        if(cost(hand,t[j].need)!=IMPOSSIBLE){
            out[n++]=j;
            if(n>=lim)break;
        }
    }
    return n;
}


/* A low registered lead can keep a same-width response which itself
   leaves a known finish, even if both are theoretically beatable.
   When short of controls this gives the opponent a choice: take the
   field at real cost, or decline into a direct threat. */
static void tension(Game *g){
    if(g->best.score>=11600 || nc(g->start)<7)return;
    Hand h=g->start;
    int checks=0;
    int fw=g->fw;
    for(int w=fw?fw:3;w<(fw?fw+1:16);w++){
        int count=0;
        for(int a=g->idx[w];a<g->idx[w+1];a++){
            Move hi=g->m[a];int k=hi.id;
            if(t[k].special || hi.q<0 || !allowed(g,k))continue;
            if(++count>70)break;
            Hand rest=h-hi.need;
            if(nc(rest)<w+1)continue;
            for(int b=a+1;b<g->idx[w+1];b++){
                if(++checks>260000)return;
                Move low=g->m[b];int id=low.id;
                if(t[id].special || power(id)>=power(k)||low.q<0||!allowed(g,id))continue;
                Hand pay=cost(rest,t[id].need);
                if(pay==IMPOSSIBLE||pay!=low.need)continue;
                int last=final(rest-pay);
                if(!last && rest!=pay)continue;
                int s=4060+mini(1250,hi.q)+mini(700,low.q)+mini(w*57,490)
                    +hi.safe*3-kx(pay)*125-WILD(pay)*210;
                if(g->opp<=w*2+2)s-=1200;
                if(!last)s+=650;
                if((g->mode&1024)&&kx(pay))s+=480;
                offer(g,0,id,k,last,0,s,9,hi.safe,hi.force);
            }
        }
    }
}
static Game arena;
API int choose(Hand hand,Hand pool,Hand *worlds,int nw,int fw,int fv,int opp,int stock,int mode,Plan *out){
    if(!hand||fw>=NW||fw<0||nw<1||nw>MAXS||!count)return -1;
    reset(); Game *g=&arena;
    g->start=hand;g->opp_pool=pool;g->fw=fw;g->fv=fv;g->nworld=nw;
    g->opp=opp;g->stock=stock;g->mode=mode;
    g->nm=0;g->ncontrol=0;
    g->attack=mode&1;g->defend=mode&2;
    g->limit=350;
    memset(&g->best,0,sizeof(Plan));
    if(!prepare(g,worlds))return -2;
    combos(g,hand,0,0,1);
    if(g->mode&8)bridge(g);
    tension(g);
    if(g->best.score<12199)fallback(g);
    *out=g->best;
    out->k=g->ncontrol;
    out->dd=g->nm;
    out->opp=opp;
    return out->n;
}

/* For responses, measure the best possible short win in this sampled
   world after the exposed lead. No actual opponent cards enter the search.
   4: all cards now. 3: unbeatable reply, controls and a known last play.
   2: answer and threat if given the next free lead. 1: ordinary answer. */
static int threat(Hand x,Hand left,int w,int lead,int cap) {
    if(!x || w>nc(x))return 0;
    int high=ceiling(left,w,nc(left));
    int best=0,seen=0;Hand prev=0;
    int controls[140],ncx=0,ready=0;
    for(int id=begin[w];id<end[w];id++){
        int value=power(id);
        if(value<=lead || t[id].special==3)continue;
        Hand take=cost(x,t[id].need);
        if(take==IMPOSSIBLE || take==prev)continue;
        prev=take;
        if(x==take)return 4;
        Hand rest=x-take;
        int beats=value>=high || t[id].special;
        if(final(rest)){
            if(beats)return 3;
            best=2;
        }
        if(!best)best=1;
        if(!beats||seen++>=cap)continue;
        if(!ready){
            ready=1;
            for(int k=1;k<NW&&k<nc(x);k++){
                int v=ceiling(left,k,nc(left)),taken=0;
                for(int j=begin[k];j<end[k];j++){
                    if(power(j)<v && !t[j].special)continue;
                    if(t[j].special==3||cost(x,t[j].need)==IMPOSSIBLE)continue;
                    if(ncx<140)controls[ncx++]=j;
                    if(++taken>=8)break;
                }
            }
        }
        for(int j=0;j<ncx;j++){
            Hand s=cost(rest,t[controls[j]].need);
            if(s==IMPOSSIBLE)continue;
            if(rest==s || final(rest-s))return 3;
            if(j>=22)continue;
            for(int k=j+1;k<ncx&&k<32;k++){
                Hand z=cost(rest-s,t[controls[k]].need);
                if(z!=IMPOSSIBLE && (z==rest-s || final(rest-s-z)))return 3;
            }
        }
    }
    return best;
}
API int dangers(Hand *hands,int n,Hand left,int id,int *out,int cap){
    if(id<1||id>count||n>64)return -1;
    for(int i=0;i<n;i++)out[i]=threat(hands[i],left,t[id].w,power(id),cap);
    return n;
}


/* Given an opponent hand that might remain after a lead, how strong
   a middle can coexist with a higher control and a known final hand? */
API int frontier(Hand opp,int w,int floor,Hand defense){
    if(w<1||w>=NW)return 0;
    int limit=ceiling(defense,w,54),best=0;
    for(int j=begin[w];j<end[w];j++){
        int v=power(j);
        if(v<limit||v<=floor||t[j].special)continue;
        Hand high=cost(opp,t[j].need);
        if(high==IMPOSSIBLE)continue;
        Hand left=opp-high;
        for(int k=j+1;k<end[w];k++){
            if(power(k)<=floor||power(k)<=best||t[k].special||power(k)>=v)continue;
            Hand mid=cost(left,t[k].need);
            if(mid==IMPOSSIBLE||cost(opp,t[k].need)!=mid)continue;
            Hand f=left-mid;
            if(!f||final(f)){best=power(k);break;}
            if(CNT(f,5)&&CNT(f,7)&&final(f-UNIT(5)-UNIT(7))){best=power(k);break;}
            if(WILD(f)&&final(f-1)){best=power(k);break;}
        }
    }
    return best;
}

/* Short response probes. A player's own material can be spent in the next
   rally. The routine only consumes hypothetical states passed by the policy. */
static Game tmp;
API int probe(Hand hand,Hand opponent,int fw,int fv,int mode,Plan *out){
    if(!hand || fw>=NW || fw<0)return -1;
    Game *g=&tmp;
    g->start=hand;g->opp_pool=opponent;g->fw=fw;g->fv=fv;
    g->nworld=1;g->opp=nc(opponent);g->stock=0;g->mode=mode;
    g->nm=0;g->ncontrol=0;g->attack=0;g->defend=0;g->limit=12;
    memset(&g->best,0,sizeof(Plan));reset();
    if(!prepare(g,&opponent))return -2;
    combos(g,hand,0,0,0);
    if(g->best.score<5400)fallback(g);
    *out=g->best;
    out->opp=nc(opponent);
    return out->n;
}
