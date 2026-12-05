#define _GNU_SOURCE
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <immintrin.h>
#include <omp.h>

#define D_DIM 64
#define CHUNK_SZ 16
#define PAGE_CHUNKS 16
#define PAGE_SZ 256

static inline double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec*1e-6; }
static inline uint64_t splitmix64(uint64_t *x){ uint64_t z=(*x+=0x9e3779b97f4a7c15ULL); z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL; z=(z^(z>>27))*0x94d049bb133111ebULL; return z^(z>>31); }
static inline float rand_uniform(uint64_t *s){ return (float)((splitmix64(s)>>40)*(1.0/16777216.0)); }
static inline float rand_normal(uint64_t *s){ float u1=rand_uniform(s); if(u1<1e-7f)u1=1e-7f; return sqrtf(-2.0f*logf(u1))*cosf(6.283185307f*rand_uniform(s)); }
static void *aligned_alloc64(size_t b){ void *p=NULL; if(posix_memalign(&p,64,b)!=0)return NULL; memset(p,0,b); return p; }
static inline int8_t clamp_i8(int v){ return v<-127?-127:(v>127?127:(int8_t)v); }

static inline float avx2_hsum_ps(__m256 v){
    __m128 lo=_mm256_castps256_ps128(v), hi=_mm256_extractf128_ps(v,1);
    lo=_mm_add_ps(lo,hi); __m128 shuf=_mm_movehdup_ps(lo), sums=_mm_add_ps(lo,shuf);
    shuf=_mm_movehl_ps(shuf,sums); return _mm_cvtss_f32(_mm_add_ss(sums,shuf));
}
static inline int32_t avx2_hsum_epi32(__m256i v){
    __m128i lo=_mm256_castsi256_si128(v), hi=_mm256_extracti128_si256(v,1);
    lo=_mm_add_epi32(lo,hi); lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(1,0,3,2)));
    lo=_mm_add_epi32(lo,_mm_shuffle_epi32(lo,_MM_SHUFFLE(2,3,0,1))); return _mm_cvtsi128_si32(lo);
}
static inline float dot64_fp32(const float *a, const float *b){
    __m256 a0=_mm256_setzero_ps(), a1=_mm256_setzero_ps();
    for(int d=0;d<64;d+=16){
        a0=_mm256_fmadd_ps(_mm256_loadu_ps(a+d),_mm256_loadu_ps(b+d),a0);
        a1=_mm256_fmadd_ps(_mm256_loadu_ps(a+d+8),_mm256_loadu_ps(b+d+8),a1);
    }
    return avx2_hsum_ps(_mm256_add_ps(a0,a1));
}
static inline int32_t avx2_box_ub_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const __m256i n0,const __m256i n1,const int8_t *L,const int8_t *U){
    __m256i l0=_mm256_load_si256((const __m256i*)L), u0=_mm256_load_si256((const __m256i*)U), b0=_mm256_blendv_epi8(u0,l0,n0);
    __m256i l1=_mm256_load_si256((const __m256i*)(L+32)), u1=_mm256_load_si256((const __m256i*)(U+32)), b1=_mm256_blendv_epi8(u1,l1,n1);
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(b1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(b1,1))));
    return avx2_hsum_epi32(acc);
}
static inline int32_t avx2_i8_dot(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i k0=_mm256_loadu_si256((const __m256i*)k), k1=_mm256_loadu_si256((const __m256i*)(k+32));
    __m256i acc=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
    acc=_mm256_add_epi32(acc,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1))));
    return avx2_hsum_epi32(acc);
}
static inline __m128i avx2_i8_dot4(const __m256i q0,const __m256i q1,const __m256i q2,const __m256i q3,const int8_t *k){
    __m256i a0,a1,a2,a3;
    { __m256i k0=_mm256_load_si256((const __m256i*)(k)), k1=_mm256_load_si256((const __m256i*)(k+32));
      a0=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a0=_mm256_add_epi32(a0,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+64)), k1=_mm256_load_si256((const __m256i*)(k+96));
      a1=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a1=_mm256_add_epi32(a1,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+128)), k1=_mm256_load_si256((const __m256i*)(k+160));
      a2=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a2=_mm256_add_epi32(a2,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    { __m256i k0=_mm256_load_si256((const __m256i*)(k+192)), k1=_mm256_load_si256((const __m256i*)(k+224));
      a3=_mm256_madd_epi16(q0,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k0)));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q1,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k0,1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q2,_mm256_cvtepi8_epi16(_mm256_castsi256_si128(k1))));
      a3=_mm256_add_epi32(a3,_mm256_madd_epi16(q3,_mm256_cvtepi8_epi16(_mm256_extracti128_si256(k1,1)))); }
    __m256i h01=_mm256_hadd_epi32(a0,a1), h23=_mm256_hadd_epi32(a2,a3), h=_mm256_hadd_epi32(h01,h23);
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h,1));
}
static inline __m256 fast_exp256_ps(__m256 x){
    x=_mm256_max_ps(x,_mm256_set1_ps(-87.0f));
    const __m256 log2e=_mm256_set1_ps(1.44269504088896341f), c1=_mm256_set1_ps(0.693359375f), c2=_mm256_set1_ps(-2.12194440e-4f);
    __m256 fx=_mm256_round_ps(_mm256_mul_ps(x,log2e),_MM_FROUND_TO_NEAREST_INT|_MM_FROUND_NO_EXC);
    x=_mm256_fnmadd_ps(fx,c2,_mm256_fnmadd_ps(fx,c1,x));
    __m256 y=_mm256_set1_ps(1.9875691500E-4f);
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.3981999507E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(8.3334519073E-3f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(4.1665795894E-2f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(1.6666665459E-1f));
    y=_mm256_fmadd_ps(y,x,_mm256_set1_ps(5.0000001201E-1f));
    y=_mm256_fmadd_ps(y,_mm256_mul_ps(x,x),x);
    y=_mm256_add_ps(y,_mm256_set1_ps(1.0f));
    __m256i emm0=_mm256_slli_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(fx),_mm256_set1_epi32(127)),23);
    return _mm256_mul_ps(y,_mm256_castsi256_ps(emm0));
}
static inline void avx2_accum_i8(float *acc,const int8_t *v,float sw_f){
    __m256 sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_loadu_ps(acc+d)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_loadu_ps(acc+d+8)));
    }
}
static inline void avx2_scale_accum_i8(float *acc,float al_f,const int8_t *v,float sw_f){
    __m256 al=_mm256_set1_ps(al_f), sw=_mm256_set1_ps(sw_f);
    for(int d=0;d<64;d+=16){
        __m128i vi=_mm_loadu_si128((const __m128i*)(v+d));
        _mm256_storeu_ps(acc+d,  _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vi)),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d),al)));
        _mm256_storeu_ps(acc+d+8,_mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vi,8))),sw,_mm256_mul_ps(_mm256_loadu_ps(acc+d+8),al)));
    }
}

typedef struct { int16_t q_i16[D_DIM]; float qs, q_l2, q_l1_err; __m256i q0,q1,q2,q3,neg_lo,neg_hi; } PreparedQ;
static void prepare_q(const float *Q, PreparedQ *pq){
    float amax=1e-12f, n2=0; for(int d=0;d<D_DIM;d++){float a=fabsf(Q[d]); if(a>amax)amax=a; n2+=Q[d]*Q[d];}
    pq->q_l2=sqrtf(n2); float qs=amax/32767.0f, inv=32767.0f/amax, l1=0; int8_t nb[64];
    for(int d=0;d<D_DIM;d++){int v=(int)lrintf(Q[d]*inv); if(v>32767)v=32767; if(v<-32767)v=-32767; pq->q_i16[d]=(int16_t)v; nb[d]=(v<0)?-1:0; l1+=fabsf(Q[d]-v*qs);}
    pq->qs=qs; pq->q_l1_err=l1;
    pq->q0=_mm256_loadu_si256((const __m256i*)pq->q_i16); pq->q1=_mm256_loadu_si256((const __m256i*)(pq->q_i16+16));
    pq->q2=_mm256_loadu_si256((const __m256i*)(pq->q_i16+32)); pq->q3=_mm256_loadu_si256((const __m256i*)(pq->q_i16+48));
    pq->neg_lo=_mm256_loadu_si256((const __m256i*)nb); pq->neg_hi=_mm256_loadu_si256((const __m256i*)(nb+32));
}


typedef struct { int16_t q[64]; __m256i q0,q1,q2,q3,z; } DNAQuery;
static void encode_dna_query(uint32_t dna32, DNAQuery *dq){
    /* 16 bases packed in 32 bits -> exact integer 0/1 one-hot in int16 -> dot product is EXACT match count 0..16 */
    for(int b=0;b<16;b++){
        uint32_t base = (dna32 >> (2*b)) & 3u;
        for(int k=0;k<4;k++) dq->q[4*b+k] = (k == (int)base) ? 1 : 0;
    }
    dq->q0=_mm256_loadu_si256((const __m256i*)dq->q);
    dq->q1=_mm256_loadu_si256((const __m256i*)(dq->q+16));
    dq->q2=_mm256_loadu_si256((const __m256i*)(dq->q+32));
    dq->q3=_mm256_loadu_si256((const __m256i*)(dq->q+48));
    dq->z = _mm256_setzero_si256();
}

typedef struct {
    int N, M2, P;
    uint32_t *dna;     /* [N] raw 32-bit 16-mers */
    int *locus_id;     /* [N] original genomic locus */
    int8_t *P_U;       /* [P, 64] exact bit-union AABB upper bound (0/1) */
    int8_t *C_U;       /* [M2, 64] chunk exact bit-union upper bound (0/1) */
    int8_t *k_i8;      /* [N, 64] exact 0/1 one-hot, zero quantization loss */
} CRISPRIndex;

static CRISPRIndex build_crispr_genome(int N, int n_guides, const uint32_t *guides, double *out_build_ms){
    double t0 = now_ms();
    CRISPRIndex ci; ci.N=N; ci.M2=N/16; ci.P=N/256;
    uint64_t *pairs = aligned_alloc64((size_t)N * sizeof(uint64_t));
    uint64_t rng = 0xDEADBEEF1234ULL;

    /* realistic biased/repetitive genome + planted 0/1/2-mismatch off-target loci */
    for(int t=0;t<N;t++){
        uint32_t seq = (uint32_t)(splitmix64(&rng) & 0xFFFFFFFFu);
        if((t & 3) != 0) seq = (seq & 0x000FFFFFu) | ((uint32_t)(t >> 4) * 0x9E3779B1u & 0xFFF00000u);
        pairs[t] = ((uint64_t)seq << 32) | (uint32_t)t;
    }
    for(int g=0;g<n_guides;g++){
        uint32_t gd = guides[g];
        int p0 = (g * 97123 + 500) % (N - 100);
        pairs[p0]     = ((uint64_t)gd << 32) | (uint32_t)p0;
        pairs[p0+17]  = ((uint64_t)(gd ^ (1u << 4)) << 32) | (uint32_t)(p0+17);
        pairs[p0+43]  = ((uint64_t)(gd ^ (1u << 12) ^ (2u << 22)) << 32) | (uint32_t)(p0+43);
    }

    /* 2-pass 16-bit radix sort by DNA sequence -> groups shared 8-nt prefixes */
    uint64_t *tmp = aligned_alloc64((size_t)N * sizeof(uint64_t));
    size_t cnt[65536];
    memset(cnt, 0, sizeof(cnt));
    for(int t=0;t<N;t++) cnt[(pairs[t] >> 32) & 0xFFFFu]++;
    size_t pos=0; for(int i=0;i<65536;i++){size_t c=cnt[i]; cnt[i]=pos; pos+=c;}
    for(int t=0;t<N;t++) tmp[cnt[(pairs[t] >> 32) & 0xFFFFu]++] = pairs[t];

    memset(cnt, 0, sizeof(cnt));
    for(int t=0;t<N;t++) cnt[(tmp[t] >> 48) & 0xFFFFu]++;
    pos=0; for(int i=0;i<65536;i++){size_t c=cnt[i]; cnt[i]=pos; pos+=c;}
    for(int t=0;t<N;t++) pairs[cnt[(tmp[t] >> 48) & 0xFFFFu]++] = tmp[t];
    free(tmp);

    ci.dna = aligned_alloc64((size_t)N*4);
    ci.locus_id = aligned_alloc64((size_t)N*4);
    ci.P_U = aligned_alloc64((size_t)ci.P*64);
    ci.C_U = aligned_alloc64((size_t)ci.M2*64);
    ci.k_i8 = aligned_alloc64((size_t)N*64);

    #pragma omp parallel for schedule(static)
    for(int p=0;p<ci.P;p++){
        int8_t pu[64]={0};
        for(int pc=0;pc<16;pc++){
            int g=p*16+pc;
            int8_t cu[64]={0};
            for(int i=0;i<16;i++){
                int t=g*16+i;
                uint32_t s = (uint32_t)(pairs[t] >> 32);
                ci.dna[t] = s;
                ci.locus_id[t] = (int)(pairs[t] & 0xFFFFFFFFu);
                int8_t *kp = &ci.k_i8[t*64];
                for(int b=0;b<16;b++){
                    uint32_t base = (s >> (2*b)) & 3u;
                    kp[4*b+base] = 1;
                    cu[4*b+base] = 1;
                    pu[4*b+base] = 1;
                }
            }
            memcpy(&ci.C_U[g*64], cu, 64);
        }
        memcpy(&ci.P_U[p*64], pu, 64);
    }
    free(pairs);
    *out_build_ms = now_ms() - t0;
    return ci;
}

/* Batch-screen B=8 gRNAs for all <= max_mm mismatch off-targets (exact recall). */
static void crispr_batch_offtarget(const CRISPRIndex *ci, int B, const uint32_t *guides,
                                   int max_mm, int *out_exact_hits, int *out_1mm_hits, int *out_2mm_hits,
                                   double *out_boltz_risk, int *out_ck)
{
    DNAQuery dq[8];
    for(int b=0;b<B;b++) encode_dna_query(guides[b], &dq[b]);
    int min_match = 16 - max_mm;

    int P = ci->P, mt = omp_get_max_threads();
    int *ex = calloc((size_t)mt*B, sizeof(int)), *m1 = calloc((size_t)mt*B, sizeof(int)), *m2 = calloc((size_t)mt*B, sizeof(int));
    double *risk = calloc((size_t)mt*B, sizeof(double));
    int ck = 0;

    /* Q >= 0 and K in {0,1}: the exact AABB bound is dot(Q, U), no negative mask. */
    #pragma omp parallel reduction(+:ck)
    {
        int tid = omp_get_thread_num();
        #pragma omp for schedule(dynamic, 16)
        for(int p=0;p<P;p++){
            const int8_t *PU = &ci->P_U[p*64];
            uint32_t mask = 0;
            for(int b=0;b<B;b++){
                int32_t pub = avx2_box_ub_dot(dq[b].q0,dq[b].q1,dq[b].q2,dq[b].q3,dq[b].z,dq[b].z, PU, PU);
                if(pub >= min_match) mask |= (1u << b);
            }
            if(!mask) continue;

            for(int pc=0;pc<16;pc++){
                int g=p*16+pc; const int8_t *CU = &ci->C_U[g*64];
                uint32_t cmask = mask;
                while(cmask){
                    int b = __builtin_ctz(cmask); cmask &= cmask - 1;
                    int32_t cub = avx2_box_ub_dot(dq[b].q0,dq[b].q1,dq[b].q2,dq[b].q3,dq[b].z,dq[b].z, CU, CU);
                    if(cub < min_match) continue;
                    ck++;
                    int bt = g*16;
                    __m128i d0=avx2_i8_dot4(dq[b].q0,dq[b].q1,dq[b].q2,dq[b].q3,&ci->k_i8[(bt+0)*64]);
                    __m128i d1=avx2_i8_dot4(dq[b].q0,dq[b].q1,dq[b].q2,dq[b].q3,&ci->k_i8[(bt+4)*64]);
                    __m128i d2=avx2_i8_dot4(dq[b].q0,dq[b].q1,dq[b].q2,dq[b].q3,&ci->k_i8[(bt+8)*64]);
                    __m128i d3=avx2_i8_dot4(dq[b].q0,dq[b].q1,dq[b].q2,dq[b].q3,&ci->k_i8[(bt+12)*64]);
                    int32_t scores[16] __attribute__((aligned(16)));
                    _mm_store_si128((__m128i*)(scores+0),  d0);
                    _mm_store_si128((__m128i*)(scores+4),  d1);
                    _mm_store_si128((__m128i*)(scores+8),  d2);
                    _mm_store_si128((__m128i*)(scores+12), d3);
                    for(int i=0;i<16;i++){
                        int s = scores[i];
                        if(s == 16) ex[tid*B+b]++;
                        else if(s == 15) m1[tid*B+b]++;
                        else if(s == 14) m2[tid*B+b]++;
                        if(s >= min_match) risk[tid*B+b] += exp((double)(s - 16) * 2.5);
                    }
                }
            }
        }
    }
    for(int b=0;b<B;b++){
        out_exact_hits[b]=0; out_1mm_hits[b]=0; out_2mm_hits[b]=0; out_boltz_risk[b]=0;
        for(int t=0;t<mt;t++){
            out_exact_hits[b]+=ex[t*B+b]; out_1mm_hits[b]+=m1[t*B+b]; out_2mm_hits[b]+=m2[t*B+b];
            out_boltz_risk[b]+=risk[t*B+b];
        }
    }
    *out_ck = ck;
    free(ex); free(m1); free(m2); free(risk);
}

static void brute_force_crispr(const CRISPRIndex *ci, int B, const uint32_t *guides, int max_mm,
                               int *out_ex, int *out_1m, int *out_2m)
{
    for(int b=0;b<B;b++){ out_ex[b]=0; out_1m[b]=0; out_2m[b]=0; }
    for(int t=0;t<ci->N;t++){
        uint32_t s = ci->dna[t];
        for(int b=0;b<B;b++){
            uint32_t x = s ^ guides[b];
            uint32_t m2 = (x | (x >> 1)) & 0x55555555u;
            int mm = __builtin_popcount(m2);
            if(mm == 0) out_ex[b]++;
            else if(mm == 1) out_1m[b]++;
            else if(mm == 2 && max_mm >= 2) out_2m[b]++;
        }
    }
}

int main(int argc, char **argv){
    int smoke = (argc > 1 && strcmp(argv[1], "smoke") == 0);
    int N = smoke ? 8192 : 1048576;
    int B = 8;
    uint32_t guides[8]; uint64_t rng = 0x13579BDFULL;
    for(int b=0;b<B;b++) guides[b] = (uint32_t)(splitmix64(&rng) & 0xFFFFFFFFu);

    double build_ms = 0;
    CRISPRIndex ci = build_crispr_genome(N, B, guides, &build_ms);

    int bf_ex[8], bf_1m[8], bf_2m[8], xp_ex[8], xp_1m[8], xp_2m[8], ck=0;
    double risk[8];
    double t0 = now_ms();
    brute_force_crispr(&ci, B, guides, 2, bf_ex, bf_1m, bf_2m);
    double bf_ms = now_ms() - t0;

    double mn_xp = 1e9, sum_xp = 0;
    for(int r=0;r<(smoke?2:15);r++){
        double s0 = now_ms();
        crispr_batch_offtarget(&ci, B, guides, 2, xp_ex, xp_1m, xp_2m, risk, &ck);
        double dt = now_ms() - s0; if(dt < mn_xp) mn_xp = dt; sum_xp += dt;
    }

    int all_match = 1;
    for(int b=0;b<B;b++)
        if(bf_ex[b]!=xp_ex[b] || bf_1m[b]!=xp_1m[b] || bf_2m[b]!=xp_2m[b]) all_match = 0;

    printf("=== CRISPR-Cas9 1M-LOCI OFF-TARGET ORACLE (N=%d, B=%d gRNAs) ===\n", N, B);
    printf("Genome Index Build (radix-sorted 16-mers): %.1f ms\n", build_ms);
    printf("Brute-Force Scan (B=%d gRNAs): %.3f ms\n", B, bf_ms);
    printf("XPv4 Exact Off-Target Batch (B=%d, <=2 mismatches): %.3f ms min / %.3f ms avg (%.1fx speedup, %.0f gRNAs/s!)\n",
           B, mn_xp, sum_xp/(smoke?2:15), bf_ms/mn_xp, B*1000.0/mn_xp);
    printf("Chunks Unpacked Across All %d gRNAs: %d / %d (%.4f%%) | Bit-Exact Recall vs Brute-Force: %s\n",
           B, ck, B*ci.M2, 100.0*ck/(B*ci.M2), all_match ? "VERIFIED EXACT" : "MISMATCH");
    for(int b=0;b<3;b++)
        printf("  gRNA #%d: exact_0mm=%d 1mm=%d 2mm=%d | Boltzmann_Risk=%.4f\n",
               b, xp_ex[b], xp_1m[b], xp_2m[b], risk[b]);

    free(ci.dna); free(ci.locus_id); free(ci.P_U); free(ci.C_U); free(ci.k_i8);
    return all_match ? 0 : 1;
}
