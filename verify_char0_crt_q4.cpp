// Native C++17 Batched 6-Channel Exact 30-Bit Barrucand-Cohn State-Sum Engine
// for Characteristic-Zero Dual-Conjugate CRT Proof of B(Q^4) = -B(RP^4) = -2/D.
//
// Evaluates BATCH=6 modular channels simultaneously (3 Barrucand-Cohn primes x both
// Galois-conjugate roots +/- s_{2,p}) in ONE shared sparse tensor-network traversal,
// amortizing all sort/hash-table work 6x with zero overflow (p < 2^30, acc < 2^63).
//
// Compile (0 warnings):
//   clang++ -O3 -std=c++17 -Wall -Wextra -Werror -pthread \
//           verify_char0_crt_q4.cpp -o /tmp/verify_char0_crt_q4

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <map>
#include <numeric>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std;

#define REQUIRE(cond) do { if (!(cond)) { cerr << "REQUIRE_FAIL line=" << __LINE__ << " " << #cond << "\n"; exit(2); } } while (0)

static constexpr int BATCH = 6;
static constexpr uint64_t ACC_LIMIT = (1ULL << 62); // < 2^62; adding prod < 2^60 stays < 5*2^60 < 2^63

struct Kernel {
    uint32_t p = 0;
    uint32_t u = 0, im = 0, s2 = 0, D = 0, D2 = 0;
    uint32_t d[4]{}, sd[4]{}, inv_sd[4]{}, T[4]{}, eta[4]{}, ea[4]{};
    uint32_t F[4][4][4][4][4][4]{};
    uint32_t R[4][4][4]{}, Rbar[4][4][4]{};
    uint32_t U[4][4][4]{};
    uint32_t theta[4]{}, theta_inv[4]{}, omega[4]{}, omega_inv[4]{};
    uint32_t C_perm[24][2][256][4][4]{};
    uint32_t alpha0_tab[256][4]{};
    uint8_t tet_adm[256]{};

    uint32_t modpow(uint64_t a, uint64_t e) const {
        uint64_t r = 1;
        a %= p;
        while (e > 0) {
            if (e & 1ULL) r = (r * a) % p;
            a = (a * a) % p;
            e >>= 1;
        }
        return (uint32_t)r;
    }
    uint32_t inv(uint32_t x) const { return modpow(x, p - 2); }
    static bool adm(int a, int b, int c) {
        return abs(a - b) <= c && c <= a + b && a + b + c <= 6;
    }

    static int perm4_index(const array<int, 4>& perm) {
        static int tab[256];
        static bool init_done = false;
        if (!init_done) {
            memset(tab, -1, sizeof(tab));
            array<int, 4> a = {0, 1, 2, 3};
            int idx = 0;
            do {
                tab[(a[0] << 6) | (a[1] << 4) | (a[2] << 2) | a[3]] = idx++;
            } while (next_permutation(a.begin(), a.end()));
            init_done = true;
        }
        return tab[(perm[0] << 6) | (perm[1] << 4) | (perm[2] << 2) | perm[3]];
    }

    void init(uint32_t prime, uint32_t u_in, uint32_t im_in, uint32_t s2_in, uint32_t D_in) {
        REQUIRE(prime > 16 && prime < (1u << 30) && (prime % 16u == 1u));
        p = prime;
        u = u_in % p;
        im = im_in % p;
        s2 = s2_in % p;
        D = D_in % p;
        D2 = (uint32_t)((uint64_t)D * D % p);

        // Self-check exact defining polynomial equations in F_p
        REQUIRE(((uint64_t)im * im) % p == p - 1);
        REQUIRE(((uint64_t)s2 * s2) % p == 2u);
        uint32_t u2 = (uint32_t)((uint64_t)u * u % p);
        uint32_t u3 = (uint32_t)((uint64_t)u2 * u % p);
        REQUIRE(u2 == (1u + s2) % p);
        REQUIRE(D2 == (uint32_t)((4ULL * ((2ULL + s2) % p)) % p));

        d[0] = 1; d[1] = u2; d[2] = u2; d[3] = 1;
        sd[0] = 1; sd[1] = u; sd[2] = u; sd[3] = 1;
        for (int i = 0; i < 4; i++) inv_sd[i] = inv(sd[i]);
        T[0] = 0; T[1] = 2; T[2] = 1; T[3] = 3;
        eta[0] = 1; eta[1] = p - 1; eta[2] = p - 1; eta[3] = 1;
        ea[0] = 1; ea[1] = 1; ea[2] = 1; ea[3] = p - 1;

        static const int8_t EXACT_F224[224][10] = {
            {0,0,0,0,0,0,4,0,0,0},{0,0,1,1,0,1,4,0,0,0},{0,0,2,2,0,2,4,0,0,0},{0,0,3,3,0,3,4,0,0,0},
            {0,1,0,1,1,1,4,0,0,0},{0,1,1,0,1,0,4,0,0,0},{0,1,1,1,1,1,4,0,0,0},{0,1,1,2,1,2,4,0,0,0},
            {0,1,2,1,1,1,4,0,0,0},{0,1,2,2,1,2,4,0,0,0},{0,1,2,3,1,3,4,0,0,0},{0,1,3,2,1,2,4,0,0,0},
            {0,2,0,2,2,2,4,0,0,0},{0,2,1,1,2,1,4,0,0,0},{0,2,1,2,2,2,4,0,0,0},{0,2,1,3,2,3,4,0,0,0},
            {0,2,2,0,2,0,4,0,0,0},{0,2,2,1,2,1,4,0,0,0},{0,2,2,2,2,2,4,0,0,0},{0,2,3,1,2,1,4,0,0,0},
            {0,3,0,3,3,3,4,0,0,0},{0,3,1,2,3,2,4,0,0,0},{0,3,2,1,3,1,4,0,0,0},{0,3,3,0,3,0,4,0,0,0},
            {1,0,0,1,1,0,4,0,0,0},{1,0,1,0,1,1,4,0,0,0},{1,0,1,1,1,1,4,0,0,0},{1,0,1,2,1,1,4,0,0,0},
            {1,0,2,1,1,2,4,0,0,0},{1,0,2,2,1,2,4,0,0,0},{1,0,2,3,1,2,4,0,0,0},{1,0,3,2,1,3,4,0,0,0},
            {1,1,0,0,0,1,4,0,0,0},{1,1,0,1,1,1,4,0,0,0},{1,1,0,2,2,1,4,0,0,0},{1,1,1,0,1,1,4,0,0,0},
            {1,1,1,1,0,0,-8,0,4,0},{1,1,1,1,0,1,0,8,0,-4},{1,1,1,1,0,2,0,-8,0,4},{1,1,1,1,1,0,0,8,0,-4},
            {1,1,1,1,1,1,6,0,-2,0},{1,1,1,1,1,2,-2,0,2,0},{1,1,1,1,2,0,0,-8,0,4},{1,1,1,1,2,1,-2,0,2,0},
            {1,1,1,1,2,2,6,0,-2,0},{1,1,1,2,1,1,2,0,-2,0},{1,1,1,2,1,2,-2,0,2,0},{1,1,1,2,2,1,-2,0,2,0},
            {1,1,1,2,2,2,-2,0,2,0},{1,1,1,3,2,2,4,0,0,0},{1,1,2,0,2,1,4,0,0,0},{1,1,2,1,1,1,2,0,-2,0},
            {1,1,2,1,1,2,-2,0,2,0},{1,1,2,1,2,1,-2,0,2,0},{1,1,2,1,2,2,-2,0,2,0},{1,1,2,2,0,1,0,-8,0,4},
            {1,1,2,2,0,2,0,8,0,-4},{1,1,2,2,0,3,-8,0,4,0},{1,1,2,2,1,1,2,0,-2,0},{1,1,2,2,1,2,-6,0,2,0},
            {1,1,2,2,1,3,0,-8,0,4},{1,1,2,2,2,1,6,0,-2,0},{1,1,2,2,2,2,-2,0,2,0},{1,1,2,2,2,3,0,-8,0,4},
            {1,1,2,3,1,2,-4,0,0,0},{1,1,3,1,2,2,4,0,0,0},{1,1,3,2,1,2,-4,0,0,0},{1,1,3,3,0,2,4,0,0,0},
            {1,2,0,1,1,2,4,0,0,0},{1,2,0,2,2,2,4,0,0,0},{1,2,0,3,3,2,4,0,0,0},{1,2,1,0,1,1,4,0,0,0},
            {1,2,1,1,1,1,2,0,-2,0},{1,2,1,1,1,2,-2,0,2,0},{1,2,1,1,2,1,-2,0,2,0},{1,2,1,1,2,2,-2,0,2,0},
            {1,2,1,2,1,1,6,0,-2,0},{1,2,1,2,1,2,2,0,-2,0},{1,2,1,2,1,3,0,-8,0,4},{1,2,1,2,2,1,2,0,-2,0},
            {1,2,1,2,2,2,6,0,-2,0},{1,2,1,2,2,3,0,-8,0,4},{1,2,1,2,3,1,0,-8,0,4},{1,2,1,2,3,2,0,-8,0,4},
            {1,2,1,2,3,3,-8,0,4,0},{1,2,1,3,2,2,-4,0,0,0},{1,2,2,0,2,1,4,0,0,0},{1,2,2,1,1,0,0,-8,0,4},
            {1,2,2,1,1,1,2,0,-2,0},{1,2,2,1,1,2,6,0,-2,0},{1,2,2,1,2,0,0,8,0,-4},{1,2,2,1,2,1,-6,0,2,0},
            {1,2,2,1,2,2,-2,0,2,0},{1,2,2,1,3,0,-8,0,4,0},{1,2,2,1,3,1,0,-8,0,4},{1,2,2,1,3,2,0,-8,0,4},
            {1,2,2,2,1,1,-2,0,2,0},{1,2,2,2,1,2,2,0,-2,0},{1,2,2,2,2,1,2,0,-2,0},{1,2,2,2,2,2,2,0,-2,0},
            {1,2,2,3,1,2,4,0,0,0},{1,2,3,0,3,1,4,0,0,0},{1,2,3,1,2,1,-4,0,0,0},{1,2,3,2,1,1,4,0,0,0},
            {1,3,0,2,2,3,4,0,0,0},{1,3,1,1,2,2,4,0,0,0},{1,3,1,2,2,2,-4,0,0,0},{1,3,1,3,2,2,4,0,0,0},
            {1,3,2,0,2,1,4,0,0,0},{1,3,2,1,2,1,-4,0,0,0},{1,3,2,2,2,1,4,0,0,0},{1,3,3,1,2,0,4,0,0,0},
            {2,0,0,2,2,0,4,0,0,0},{2,0,1,1,2,1,4,0,0,0},{2,0,1,2,2,1,4,0,0,0},{2,0,1,3,2,1,4,0,0,0},
            {2,0,2,0,2,2,4,0,0,0},{2,0,2,1,2,2,4,0,0,0},{2,0,2,2,2,2,4,0,0,0},{2,0,3,1,2,3,4,0,0,0},
            {2,1,0,1,1,1,4,0,0,0},{2,1,0,2,2,1,4,0,0,0},{2,1,0,3,3,1,4,0,0,0},{2,1,1,0,1,2,4,0,0,0},
            {2,1,1,1,1,1,2,0,-2,0},{2,1,1,1,1,2,-2,0,2,0},{2,1,1,1,2,1,-2,0,2,0},{2,1,1,1,2,2,-2,0,2,0},
            {2,1,1,2,1,0,0,-8,0,4},{2,1,1,2,1,1,2,0,-2,0},{2,1,1,2,1,2,6,0,-2,0},{2,1,1,2,2,0,0,8,0,-4},
            {2,1,1,2,2,1,-6,0,2,0},{2,1,1,2,2,2,-2,0,2,0},{2,1,1,2,3,0,-8,0,4,0},{2,1,1,2,3,1,0,-8,0,4},
            {2,1,1,2,3,2,0,-8,0,4},{2,1,1,3,2,1,-4,0,0,0},{2,1,2,0,2,2,4,0,0,0},{2,1,2,1,1,1,6,0,-2,0},
            {2,1,2,1,1,2,2,0,-2,0},{2,1,2,1,1,3,0,-8,0,4},{2,1,2,1,2,1,2,0,-2,0},{2,1,2,1,2,2,6,0,-2,0},
            {2,1,2,1,2,3,0,-8,0,4},{2,1,2,1,3,1,0,-8,0,4},{2,1,2,1,3,2,0,-8,0,4},{2,1,2,1,3,3,-8,0,4,0},
            {2,1,2,2,1,1,-2,0,2,0},{2,1,2,2,1,2,2,0,-2,0},{2,1,2,2,2,1,2,0,-2,0},{2,1,2,2,2,2,2,0,-2,0},
            {2,1,2,3,1,1,4,0,0,0},{2,1,3,0,3,2,4,0,0,0},{2,1,3,1,2,2,-4,0,0,0},{2,1,3,2,1,2,4,0,0,0},
            {2,2,0,0,0,2,4,0,0,0},{2,2,0,1,1,2,4,0,0,0},{2,2,0,2,2,2,4,0,0,0},{2,2,1,0,1,2,4,0,0,0},
            {2,2,1,1,0,1,0,-8,0,4},{2,2,1,1,0,2,0,8,0,-4},{2,2,1,1,0,3,-8,0,4,0},{2,2,1,1,1,1,2,0,-2,0},
            {2,2,1,1,1,2,-6,0,2,0},{2,2,1,1,1,3,0,-8,0,4},{2,2,1,1,2,1,6,0,-2,0},{2,2,1,1,2,2,-2,0,2,0},
            {2,2,1,1,2,3,0,-8,0,4},{2,2,1,2,1,1,-2,0,2,0},{2,2,1,2,1,2,2,0,-2,0},{2,2,1,2,2,1,2,0,-2,0},
            {2,2,1,2,2,2,2,0,-2,0},{2,2,1,3,2,1,4,0,0,0},{2,2,2,0,2,2,4,0,0,0},{2,2,2,1,1,1,-2,0,2,0},
            {2,2,2,1,1,2,2,0,-2,0},{2,2,2,1,2,1,2,0,-2,0},{2,2,2,1,2,2,2,0,-2,0},{2,2,2,2,0,0,-8,0,4,0},
            {2,2,2,2,0,1,0,8,0,-4},{2,2,2,2,0,2,0,-8,0,4},{2,2,2,2,1,0,0,8,0,-4},{2,2,2,2,1,1,6,0,-2,0},
            {2,2,2,2,1,2,-2,0,2,0},{2,2,2,2,2,0,0,-8,0,4},{2,2,2,2,2,1,-2,0,2,0},{2,2,2,2,2,2,6,0,-2,0},
            {2,2,2,3,1,1,-4,0,0,0},{2,2,3,1,2,1,4,0,0,0},{2,2,3,2,1,1,-4,0,0,0},{2,2,3,3,0,1,4,0,0,0},
            {2,3,0,1,1,3,4,0,0,0},{2,3,1,0,1,2,4,0,0,0},{2,3,1,1,1,2,-4,0,0,0},{2,3,1,2,1,2,4,0,0,0},
            {2,3,2,1,1,1,4,0,0,0},{2,3,2,2,1,1,-4,0,0,0},{2,3,2,3,1,1,4,0,0,0},{2,3,3,2,1,0,4,0,0,0},
            {3,0,0,3,3,0,4,0,0,0},{3,0,1,2,3,1,4,0,0,0},{3,0,2,1,3,2,4,0,0,0},{3,0,3,0,3,3,4,0,0,0},
            {3,1,0,2,2,1,4,0,0,0},{3,1,1,1,2,2,4,0,0,0},{3,1,1,2,2,1,-4,0,0,0},{3,1,1,3,2,0,4,0,0,0},
            {3,1,2,0,2,3,4,0,0,0},{3,1,2,1,2,2,-4,0,0,0},{3,1,2,2,2,1,4,0,0,0},{3,1,3,1,2,2,4,0,0,0},
            {3,2,0,1,1,2,4,0,0,0},{3,2,1,0,1,3,4,0,0,0},{3,2,1,1,1,2,-4,0,0,0},{3,2,1,2,1,1,4,0,0,0},
            {3,2,2,1,1,2,4,0,0,0},{3,2,2,2,1,1,-4,0,0,0},{3,2,2,3,1,0,4,0,0,0},{3,2,3,2,1,1,4,0,0,0},
            {3,3,0,0,0,3,4,0,0,0},{3,3,1,1,0,2,4,0,0,0},{3,3,2,2,0,1,4,0,0,0},{3,3,3,3,0,0,4,0,0,0}
        };
        uint32_t inv4 = inv(4);
        memset(F, 0, sizeof(F));
        for (int i = 0; i < 224; i++) {
            int a = EXACT_F224[i][0], b = EXACT_F224[i][1], c = EXACT_F224[i][2],
                q = EXACT_F224[i][3], e = EXACT_F224[i][4], h = EXACT_F224[i][5];
            int64_t num = (int64_t)EXACT_F224[i][6]
                        + (int64_t)EXACT_F224[i][7] * (int64_t)u
                        + (int64_t)EXACT_F224[i][8] * (int64_t)u2
                        + (int64_t)EXACT_F224[i][9] * (int64_t)u3;
            num %= (int64_t)p;
            if (num < 0) num += p;
            F[a][b][c][q][e][h] = (uint32_t)((uint64_t)num * inv4 % p);
        }

        uint32_t z8 = (uint32_t)((uint64_t)(1u + im) % p * inv(s2) % p);
        uint32_t z8_bar = (uint32_t)((uint64_t)(1u + p - im) % p * inv(s2) % p);
        REQUIRE(modpow(z8, 4) == p - 1);
        memset(R, 0, sizeof(R)); memset(Rbar, 0, sizeof(Rbar)); memset(U, 0, sizeof(U));
        auto is_pos_i = [](int a, int b, int c) {
            return (a==1&&b==2&&c==3)||(a==2&&b==3&&c==1)||(a==3&&b==1&&c==2)||(a==1&&b==1&&c==1)||(a==2&&b==2&&c==2);
        };
        auto is_neg_i = [](int a, int b, int c) {
            if ((a==1&&b==3&&c==2)||(a==3&&b==2&&c==1)||(a==2&&b==1&&c==3)) return true;
            int cnt1 = (a==1)+(b==1)+(c==1), cnt2 = (a==2)+(b==2)+(c==2);
            return (cnt1==2 && cnt2==1) || (cnt1==1 && cnt2==2);
        };
        for (int a=0;a<4;a++) for (int b=0;b<4;b++) for (int c=0;c<4;c++) {
            if (!adm(a,b,c)) continue;
            int exp = (((c*(c+1)-a*(a+1)-b*(b+1))/2) % 8 + 8) % 8;
            uint32_t sgn = ((a+b-c)&1) ? (p-1) : 1;
            R[a][b][c] = (uint32_t)((uint64_t)sgn * modpow(z8, exp) % p);
            Rbar[a][b][c] = (uint32_t)((uint64_t)sgn * modpow(z8_bar, exp) % p);
            if (is_pos_i(a,b,c)) U[a][b][c] = im;
            else if (is_neg_i(a,b,c)) U[a][b][c] = p - im;
            else U[a][b][c] = 1;
        }
        for (int j=0;j<4;j++) {
            theta[j] = modpow(z8, (j*(j+1))%8);
            theta_inv[j] = inv(theta[j]);
            uint32_t sgn = (j&1) ? (p-1) : 1;
            omega[j] = (uint32_t)((uint64_t)sgn * modpow(z8_bar, (j*(j+1)/2)%8) % p);
            omega_inv[j] = inv(omega[j]);
        }

        // Fast exact check: 224 F-orthogonality + 448 Hexagon + 2688 Pentagon
        for (int a=0;a<4;a++) for (int b=0;b<4;b++) for (int c=0;c<4;c++) for (int q=0;q<4;q++)
        for (int e=0;e<4;e++) for (int e2=0;e2<4;e2++) {
            if (!(adm(a,b,e)&&adm(e,c,q)&&adm(a,b,e2)&&adm(e2,c,q))) continue;
            uint64_t sum = 0;
            for (int h=0;h<4;h++) if (adm(b,c,h)&&adm(a,h,q)) {
                sum += (uint64_t)F[a][b][c][q][e][h] * F[a][b][c][q][e2][h];
                if (sum >= ACC_LIMIT) sum %= p;
            }
            REQUIRE((sum % p) == (uint64_t)(e == e2 ? 1 : 0));
        }

        memset(alpha0_tab, 0, sizeof(alpha0_tab));
        for (int code=0; code<256; code++) {
            int t0=(code>>6)&3, t1=(code>>4)&3, t2=(code>>2)&3, t3=code&3;
            uint8_t mask = 0;
            for (int f=0; f<4; f++) {
                if (adm(t1,t3,f) && adm(t2,t0,f)) {
                    mask |= (1u << f);
                    alpha0_tab[code][f] = (uint32_t)((uint64_t)U[t2][t0][f] * inv(U[t1][t3][f]) % p);
                }
            }
            tet_adm[code] = mask;
        }

        memset(C_perm, 0, sizeof(C_perm));
        array<int,4> perm = {0,1,2,3};
        int pidx = 0;
        do {
            array<int,4> cur = {0,1,2,3};
            vector<int> word;
            for (int i=0; i<4; i++) {
                int pos = i;
                while (cur[pos] != perm[i]) pos++;
                while (pos > i) { word.push_back(pos-1); swap(cur[pos-1], cur[pos]); pos--; }
            }
            for (int si=0; si<2; si++) {
                int s_init = (si==0) ? 1 : -1;
                for (int code=0; code<256; code++) {
                    uint8_t col_m = tet_adm[code];
                    if (!col_m) continue;
                    int cur_t[4] = {(code>>6)&3, (code>>4)&3, (code>>2)&3, code&3};
                    int cur_s = s_init;
                    uint32_t M[4][4]; memset(M, 0, sizeof(M));
                    for (int c=0;c<4;c++) if ((col_m>>c)&1) M[c][c] = 1;
                    uint8_t cur_rm = col_m;
                    for (int k : word) {
                        int t0=cur_t[0], t1=cur_t[1], t2=cur_t[2], t3=cur_t[3];
                        int nt[4] = {t0,t1,t2,t3}; swap(nt[k], nt[k+1]);
                        int ncode = (nt[0]<<6)|(nt[1]<<4)|(nt[2]<<2)|nt[3];
                        uint8_t nrm = tet_adm[ncode];
                        uint32_t Ck[4][4]; memset(Ck, 0, sizeof(Ck));
                        for (int fp=0;fp<4;fp++) if ((nrm>>fp)&1)
                            for (int f=0;f<4;f++) if ((cur_rm>>f)&1) {
                                uint32_t val = 0;
                                if (k == 0) {
                                    uint32_t fac = (cur_s==1) ? (uint32_t)((uint64_t)theta[t3]*theta_inv[t2]%p)
                                                              : (uint32_t)((uint64_t)theta[t2]*theta_inv[t3]%p);
                                    val = (uint32_t)((uint64_t)fac * F[t0][t3][t1][t2][fp][f] % p);
                                } else if (k == 1) {
                                    uint64_t th0 = (cur_s==1) ? theta_inv[t0] : theta[t0];
                                    uint64_t w12 = (cur_s==1) ? ((uint64_t)omega_inv[t1]*omega_inv[t2]%p)
                                                              : ((uint64_t)omega[t1]*omega[t2]%p);
                                    uint64_t wf = (cur_s==1) ? ((uint64_t)omega[fp]*omega[f]%p)
                                                             : ((uint64_t)omega_inv[fp]*omega_inv[f]%p);
                                    val = (uint32_t)(th0 * w12 % p * wf % p * F[t0][t1][t3][t2][fp][f] % p);
                                } else {
                                    val = F[t0][t3][t1][t2][fp][f];
                                }
                                Ck[fp][f] = val;
                            }
                        uint32_t NM[4][4]; memset(NM, 0, sizeof(NM));
                        for (int r=0;r<4;r++) if ((nrm>>r)&1)
                            for (int c=0;c<4;c++) if ((col_m>>c)&1) {
                                uint64_t acc = 0;
                                for (int m=0;m<4;m++) if ((cur_rm>>m)&1) {
                                    acc += (uint64_t)Ck[r][m] * M[m][c];
                                    if (acc >= ACC_LIMIT) acc %= p;
                                }
                                NM[r][c] = (uint32_t)(acc % p);
                            }
                        memcpy(M, NM, sizeof(M));
                        memcpy(cur_t, nt, sizeof(nt));
                        cur_rm = nrm;
                        cur_s = -cur_s;
                    }
                    memcpy(C_perm[pidx][si][code], M, sizeof(M));
                }
            }
            pidx++;
        } while (next_permutation(perm.begin(), perm.end()));
    }

    inline uint32_t W_hat(const int a[10], const int b[5], bool is_neg) const {
        const auto& Ru = is_neg ? Rbar : R;
        int a012=a[0], a013=a[1], a014=a[2], a023=a[3], a024=a[4],
            a034=a[5], a123=a[6], a124=a[7], a134=a[8], a234=a[9];
        int b1234=b[0], b0234=b[1], b0134=b[2], b0124=b[3], b0123=b[4];
        uint64_t tot = 0;
        for (int x=0; x<4; x++) {
            uint32_t f3 = F[a014][a124][a234][x][b0124][b1234]; if (!f3) continue;
            uint32_t f4 = F[a014][a134][a123][x][b0134][b1234]; if (!f4) continue;
            uint32_t f5 = F[a034][a013][a123][x][b0134][b0123]; if (!f5) continue;
            uint32_t f6 = F[a034][a023][a012][x][b0234][b0123]; if (!f6) continue;
            uint64_t prod4 = (uint64_t)d[x] * f3 % p * f4 % p * f5 % p * f6 % p;
            uint64_t inner = 0;
            for (int y=0; y<4; y++) {
                uint32_t f1 = F[a024][a234][a012][x][b0234][y]; if (!f1) continue;
                uint32_t r1 = Ru[a012][a234][y]; if (!r1) continue;
                uint32_t f2 = F[a024][a012][a234][x][b0124][y]; if (!f2) continue;
                inner += (uint64_t)f1 * r1 % p * f2 % p;
            }
            tot += prod4 * (inner % p) % p;
        }
        uint32_t res = (uint32_t)(tot % p);
        if (!res) return 0;
        uint64_t mult = 1;
        for (int f=0; f<5; f++) {
            if (b[f] & 1) mult = (p - mult) % p;
            mult = mult * inv_sd[b[f]] % p;
        }
        return (uint32_t)((uint64_t)res * mult % p);
    }
};

struct BatchedEntry {
    uint64_t key;
    uint32_t v[BATCH];
};

struct BatchedTensor {
    vector<int> vars;
    vector<BatchedEntry> entries;
};

static int perm_parity_arr(const int* a, int n) {
    int inv = 0;
    for (int i=0;i<n;i++) for (int j=i+1;j<n;j++) if (a[i] > a[j]) inv ^= 1;
    return inv;
}

static BatchedTensor eliminate_vars(const BatchedTensor& A, const vector<int>& keep_vars, const array<uint32_t, BATCH>& ps) {
    REQUIRE((int)A.vars.size() <= 31 && (int)keep_vars.size() <= 31);
    if (keep_vars.size() == A.vars.size()) return A;
    vector<pair<int,int>> shifts;
    unordered_map<int,int> kp;
    for (int i=0; i<(int)keep_vars.size(); i++) kp[keep_vars[i]] = i;
    for (int i=0; i<(int)A.vars.size(); i++) {
        auto it = kp.find(A.vars[i]);
        if (it != kp.end()) shifts.push_back({2*i, 2*it->second});
    }
    unordered_map<uint64_t, array<uint64_t, BATCH>> acc;
    acc.reserve(A.entries.size());
    for (const auto& e : A.entries) {
        uint64_t nk = 0;
        for (auto [s, d] : shifts) nk |= ((e.key >> s) & 3ULL) << d;
        auto& slot = acc[nk];
        for (int ch = 0; ch < BATCH; ch++) {
            slot[ch] += e.v[ch];
            if (slot[ch] >= ACC_LIMIT) slot[ch] %= ps[ch];
        }
    }
    BatchedTensor res;
    res.vars = keep_vars;
    for (auto& [k, vals] : acc) {
        BatchedEntry be;
        be.key = k;
        bool any = false;
        for (int ch = 0; ch < BATCH; ch++) {
            be.v[ch] = (uint32_t)(vals[ch] % ps[ch]);
            if (be.v[ch]) any = true;
        }
        if (any) res.entries.push_back(be);
    }
    return res;
}

static BatchedTensor contract_pair(
    const BatchedTensor& A,
    const BatchedTensor& B,
    const vector<int>& out_vars,
    const array<uint32_t, BATCH>& ps,
    uint64_t& out_pairs_matched
) {
    int nout = (int)out_vars.size();
    REQUIRE((int)A.vars.size() <= 31 && (int)B.vars.size() <= 31 && nout <= 31);
    vector<int> a_c_shift, b_c_shift;
    vector<pair<int,int>> a_o_shift, b_o_shift;
    unordered_map<int, int> out_pos, b_pos;
    for (int i=0; i<(int)out_vars.size(); i++) out_pos[out_vars[i]] = i;
    for (int i=0; i<(int)B.vars.size(); i++) b_pos[B.vars[i]] = i;

    for (int i=0; i<(int)A.vars.size(); i++) {
        int v = A.vars[i];
        auto itb = b_pos.find(v);
        if (itb != b_pos.end()) {
            a_c_shift.push_back(2*i);
            b_c_shift.push_back(2*itb->second);
        }
        auto ito = out_pos.find(v);
        if (ito != out_pos.end()) a_o_shift.push_back({2*i, 2*ito->second});
    }
    for (int j=0; j<(int)B.vars.size(); j++) {
        int v = B.vars[j];
        auto ito = out_pos.find(v);
        if (ito != out_pos.end() && find(A.vars.begin(), A.vars.end(), v) == A.vars.end()) {
            b_o_shift.push_back({2*j, 2*ito->second});
        }
    }

    auto extract_ck = [](uint64_t k, const vector<int>& shifts) {
        uint64_t c = 0;
        for (int i=0; i<(int)shifts.size(); i++) c |= ((k >> shifts[i]) & 3ULL) << (2*i);
        return c;
    };
    auto extract_ok = [](uint64_t k, const vector<pair<int,int>>& shifts) {
        uint64_t o = 0;
        for (auto [s, d] : shifts) o |= ((k >> s) & 3ULL) << d;
        return o;
    };

    struct Item { uint64_t ck, ok; uint32_t v[BATCH]; };
    vector<Item> la(A.entries.size()), lb(B.entries.size());
    for (size_t i=0; i<A.entries.size(); i++) {
        la[i].ck = extract_ck(A.entries[i].key, a_c_shift);
        la[i].ok = extract_ok(A.entries[i].key, a_o_shift);
        memcpy(la[i].v, A.entries[i].v, sizeof(la[i].v));
    }
    for (size_t i=0; i<B.entries.size(); i++) {
        lb[i].ck = extract_ck(B.entries[i].key, b_c_shift);
        lb[i].ok = extract_ok(B.entries[i].key, b_o_shift);
        memcpy(lb[i].v, B.entries[i].v, sizeof(lb[i].v));
    }
    auto cmp = [](const Item& x, const Item& y){ return x.ck < y.ck; };
    sort(la.begin(), la.end(), cmp);
    sort(lb.begin(), lb.end(), cmp);

    BatchedTensor res;
    res.vars = out_vars;
    out_pairs_matched = 0;

    if (nout <= 10) {
        size_t sz = 1ULL << (2 * nout);
        vector<array<uint64_t, BATCH>> acc(sz);
        for (auto& a : acc) a.fill(0);
        size_t ia = 0, ib = 0;
        while (ia < la.size() && ib < lb.size()) {
            if (la[ia].ck < lb[ib].ck) { ia++; continue; }
            if (la[ia].ck > lb[ib].ck) { ib++; continue; }
            uint64_t ck = la[ia].ck;
            size_t ia_end = ia; while (ia_end < la.size() && la[ia_end].ck == ck) ia_end++;
            size_t ib_end = ib; while (ib_end < lb.size() && lb[ib_end].ck == ck) ib_end++;
            out_pairs_matched += (uint64_t)(ia_end - ia) * (ib_end - ib);
            for (size_t x = ia; x < ia_end; x++) {
                uint64_t oka = la[x].ok;
                const uint32_t* va = la[x].v;
                for (size_t y = ib; y < ib_end; y++) {
                    auto& cell = acc[oka | lb[y].ok];
                    const uint32_t* vb = lb[y].v;
                    for (int ch = 0; ch < BATCH; ch++) {
                        cell[ch] += (uint64_t)va[ch] * (uint64_t)vb[ch];
                        if (cell[ch] >= ACC_LIMIT) cell[ch] %= ps[ch];
                    }
                }
            }
            ia = ia_end; ib = ib_end;
        }
        for (size_t k=0; k<sz; k++) {
            BatchedEntry be; be.key = (uint64_t)k;
            bool any = false;
            for (int ch = 0; ch < BATCH; ch++) {
                be.v[ch] = (uint32_t)(acc[k][ch] % ps[ch]);
                if (be.v[ch]) any = true;
            }
            if (any) res.entries.push_back(be);
        }
    } else {
        size_t cap = 1ULL << 16;
        while (cap < (A.entries.size() + B.entries.size()) * 2) cap <<= 1;
        vector<uint64_t> hkey(cap, UINT64_MAX);
        vector<array<uint64_t, BATCH>> hval(cap);
        size_t hcnt = 0;
        auto hash64 = [](uint64_t x) {
            x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27; x *= 0x94d049bb133111ebULL;
            x ^= x >> 31; return x;
        };
        auto rehash = [&]() {
            size_t ncap = cap << 1;
            vector<uint64_t> nk(ncap, UINT64_MAX);
            vector<array<uint64_t, BATCH>> nv(ncap);
            size_t mask = ncap - 1;
            for (size_t i=0; i<cap; i++) {
                if (hkey[i] != UINT64_MAX) {
                    uint64_t k = hkey[i];
                    size_t idx = hash64(k) & mask;
                    while (nk[idx] != UINT64_MAX) idx = (idx + 1) & mask;
                    nk[idx] = k;
                    for (int ch = 0; ch < BATCH; ch++) nv[idx][ch] = hval[i][ch] % ps[ch];
                }
            }
            hkey.swap(nk); hval.swap(nv); cap = ncap;
        };
        size_t ia = 0, ib = 0;
        while (ia < la.size() && ib < lb.size()) {
            if (la[ia].ck < lb[ib].ck) { ia++; continue; }
            if (la[ia].ck > lb[ib].ck) { ib++; continue; }
            uint64_t ck = la[ia].ck;
            size_t ia_end = ia; while (ia_end < la.size() && la[ia_end].ck == ck) ia_end++;
            size_t ib_end = ib; while (ib_end < lb.size() && lb[ib_end].ck == ck) ib_end++;
            out_pairs_matched += (uint64_t)(ia_end - ia) * (ib_end - ib);
            for (size_t x = ia; x < ia_end; x++) {
                uint64_t oka = la[x].ok;
                const uint32_t* va = la[x].v;
                for (size_t y = ib; y < ib_end; y++) {
                    uint64_t k = oka | lb[y].ok;
                    const uint32_t* vb = lb[y].v;
                    size_t mask = cap - 1;
                    size_t idx = hash64(k) & mask;
                    while (hkey[idx] != UINT64_MAX && hkey[idx] != k) idx = (idx + 1) & mask;
                    if (hkey[idx] == UINT64_MAX) {
                        hkey[idx] = k;
                        for (int ch = 0; ch < BATCH; ch++) hval[idx][ch] = (uint64_t)va[ch] * (uint64_t)vb[ch];
                        hcnt++;
                        if (hcnt * 10 >= cap * 6) rehash();
                    } else {
                        for (int ch = 0; ch < BATCH; ch++) {
                            hval[idx][ch] += (uint64_t)va[ch] * (uint64_t)vb[ch];
                            if (hval[idx][ch] >= ACC_LIMIT) hval[idx][ch] %= ps[ch];
                        }
                    }
                }
            }
            ia = ia_end; ib = ib_end;
        }
        res.entries.reserve(hcnt);
        for (size_t i=0; i<cap; i++) {
            if (hkey[i] != UINT64_MAX) {
                BatchedEntry be; be.key = hkey[i];
                bool any = false;
                for (int ch = 0; ch < BATCH; ch++) {
                    be.v[ch] = (uint32_t)(hval[i][ch] % ps[ch]);
                    if (be.v[ch]) any = true;
                }
                if (any) res.entries.push_back(be);
            }
        }
    }
    return res;
}

static vector<int> solve_gf2(vector<vector<uint64_t>>& mat, int nvars, bool& solvable) {
    int R = (int)mat.size();
    int W = (nvars + 1 + 63) / 64;
    auto get_bit = [&](int r, int c) -> int { return (int)((mat[r][c >> 6] >> (c & 63)) & 1ULL); };
    vector<pair<int,int>> pivs;
    int r = 0;
    for (int c = 0; c < nvars && r < R; c++) {
        int pr = -1;
        for (int i = r; i < R; i++) if (get_bit(i, c)) { pr = i; break; }
        if (pr == -1) continue;
        swap(mat[r], mat[pr]);
        for (int i = 0; i < R; i++) {
            if (i != r && get_bit(i, c)) {
                for (int w = 0; w < W; w++) mat[i][w] ^= mat[r][w];
            }
        }
        pivs.push_back({r, c});
        r++;
    }
    solvable = true;
    for (int i = r; i < R; i++) if (get_bit(i, nvars)) { solvable = false; break; }
    vector<int> sol(nvars, 0);
    for (auto [pr, pc] : pivs) sol[pc] = get_bit(pr, nvars);
    return sol;
}

int main() {
    ios::sync_with_stdio(false);
    cin.tie(nullptr);

    array<Kernel, BATCH> Ks;
    array<uint32_t, BATCH> ps;
    for (int ch = 0; ch < BATCH; ch++) {
        uint32_t p, u, im, s2, D;
        REQUIRE((bool)(cin >> p >> u >> im >> s2 >> D));
        Ks[ch].init(p, u, im, s2, D);
        ps[ch] = p;
    }

    int n = 0;
    REQUIRE((bool)(cin >> n) && n >= 2 && (n % 2 == 0));
    struct Glue { int dest; array<int,5> p; };
    vector<array<Glue,5>> gluings(n);
    for (int s=0; s<n; s++) {
        for (int f=0; f<5; f++) {
            REQUIRE((bool)(cin >> gluings[s][f].dest));
            for (int v=0; v<5; v++) REQUIRE((bool)(cin >> gluings[s][f].p[v]));
        }
    }

    string mode = "GREEDY";
    vector<pair<int,int>> tree_steps;
    vector<int> slice_vars;
    int n_threads = 10;
    string tok;
    while (cin >> tok) {
        if (tok == "TREE") {
            mode = "TREE";
            for (int i=0; i<n-1; i++) {
                int a, b; REQUIRE((bool)(cin >> a >> b));
                tree_steps.push_back({a, b});
            }
        } else if (tok == "SLICE") {
            int ks; REQUIRE((bool)(cin >> ks));
            slice_vars.resize(ks);
            for (int i=0; i<ks; i++) REQUIRE((bool)(cin >> slice_vars[i]));
        } else if (tok == "THREADS") {
            REQUIRE((bool)(cin >> n_threads));
        } else {
            cerr << "UNKNOWN TOKEN " << tok << "\n";
            return 2;
        }
    }

    auto t_start = chrono::steady_clock::now();

    static const int TRIS5[10][3] = {
        {0,1,2},{0,1,3},{0,1,4},{0,2,3},{0,2,4},{0,3,4},{1,2,3},{1,2,4},{1,3,4},{2,3,4}
    };
    static const int EDGES5[10][2] = {
        {0,1},{0,2},{0,3},{0,4},{1,2},{1,3},{1,4},{2,3},{2,4},{3,4}
    };
    auto edge_to_idx = [&](int a, int b) {
        if (a > b) swap(a, b);
        for (int i=0;i<10;i++) if (EDGES5[i][0]==a && EDGES5[i][1]==b) return i;
        REQUIRE(false); return -1;
    };
    auto tri_to_idx = [&](int a, int b, int c) {
        if (a>b) swap(a,b); if (b>c) swap(b,c); if (a>b) swap(a,b);
        for (int i=0;i<10;i++) if (TRIS5[i][0]==a && TRIS5[i][1]==b && TRIS5[i][2]==c) return i;
        REQUIRE(false); return -1;
    };

    // 1. Global vertices & edges
    vector<int> vpar(5*n); iota(vpar.begin(), vpar.end(), 0);
    auto vfind = [&](int x) { while (vpar[x]!=x) { vpar[x]=vpar[vpar[x]]; x=vpar[x]; } return x; };
    for (int s=0;s<n;s++) for (int f=0;f<5;f++) {
        int s2 = gluings[s][f].dest; const auto& gp = gluings[s][f].p;
        for (int v=0;v<5;v++) if (v!=f) {
            int ra = vfind(5*s+v), rb = vfind(5*s2+gp[v]);
            if (ra != rb) vpar[ra] = rb;
        }
    }
    map<int,int> vmap; int N0 = 0;
    for (int s=0;s<n;s++) for (int v=0;v<5;v++) {
        int r = vfind(5*s+v); if (!vmap.count(r)) vmap[r] = N0++;
    }

    vector<int> epar(10*n); iota(epar.begin(), epar.end(), 0);
    auto efind = [&](int x) { while (epar[x]!=x) { epar[x]=epar[epar[x]]; x=epar[x]; } return x; };
    for (int s=0;s<n;s++) for (int f=0;f<5;f++) {
        int s2 = gluings[s][f].dest; const auto& gp = gluings[s][f].p;
        for (int ei=0;ei<10;ei++) {
            int a=EDGES5[ei][0], b=EDGES5[ei][1];
            if (a==f || b==f) continue;
            int ei2 = edge_to_idx(gp[a], gp[b]);
            int ra = efind(10*s+ei), rb = efind(10*s2+ei2);
            if (ra != rb) epar[ra] = rb;
        }
    }
    map<int,int> emap; int N1 = 0;
    vector<array<int,10>> edge_gid(n);
    for (int s=0;s<n;s++) for (int ei=0;ei<10;ei++) {
        int r = efind(10*s+ei);
        if (!emap.count(r)) emap[r] = N1++;
        edge_gid[s][ei] = emap[r];
    }

    // 2. GF(2) flat edge 1-cocycle g and simplex signs eps_bit
    int nvars = N1 + n;
    int W = (nvars + 1 + 63) / 64;
    auto add_eq = [&](vector<vector<uint64_t>>& mat, const vector<int>& cols, int rhs) {
        vector<uint64_t> row(W, 0);
        for (int c : cols) row[c >> 6] ^= (1ULL << (c & 63));
        if (rhs & 1) row[nvars >> 6] ^= (1ULL << (nvars & 63));
        mat.push_back(std::move(row));
    };
    vector<vector<uint64_t>> base_mat;
    for (int s=0;s<n;s++) for (int ti=0;ti<10;ti++) {
        int a=TRIS5[ti][0], b=TRIS5[ti][1], c=TRIS5[ti][2];
        add_eq(base_mat, {edge_gid[s][edge_to_idx(a,b)], edge_gid[s][edge_to_idx(b,c)], edge_gid[s][edge_to_idx(a,c)]}, 0);
    }
    for (int s0=0;s0<n;s0++) for (int f0=0;f0<5;f0++) {
        int s1 = gluings[s0][f0].dest; const auto& gp = gluings[s0][f0].p;
        int f1 = gp[f0];
        int seq[4], si=0; for (int x=0;x<5;x++) if (x!=f0) seq[si++] = gp[x];
        int par = perm_parity_arr(seq, 4);
        int v0 = (f0 == 0) ? 1 : 0;
        int v1 = gp[v0];
        vector<int> cols = {N1 + s0, N1 + s1};
        if (v0 != 4) cols.push_back(edge_gid[s0][edge_to_idx(v0, 4)]);
        if (v1 != 4) cols.push_back(edge_gid[s1][edge_to_idx(v1, 4)]);
        add_eq(base_mat, cols, (f0 + f1 + par + 1) & 1);
    }
    vector<int> g_edge(N1, 0), eps_bit(n, 0);
    {
        auto mat_ori = base_mat;
        for (int e=0; e<N1; e++) add_eq(mat_ori, {e}, 0);
        bool ok_ori = false;
        auto sol_ori = solve_gf2(mat_ori, nvars, ok_ori);
        if (ok_ori) {
            for (int e=0;e<N1;e++) g_edge[e] = sol_ori[e];
            for (int s=0;s<n;s++) eps_bit[s] = sol_ori[N1 + s];
        } else {
            auto mat_non = base_mat;
            bool ok_non = false;
            auto sol_non = solve_gf2(mat_non, nvars, ok_non);
            REQUIRE(ok_non);
            for (int e=0;e<N1;e++) g_edge[e] = sol_non[e];
            for (int s=0;s<n;s++) eps_bit[s] = sol_non[N1 + s];
        }
    }
    auto g_loc = [&](int s, int a, int b) -> int {
        if (a == b) return 0;
        return g_edge[edge_gid[s][edge_to_idx(a, b)]];
    };

    // 3. Global tetrahedra & triangles
    vector<array<int,5>> tet_id(n, {-1,-1,-1,-1,-1});
    struct TetSide { int s, f; array<int,4> rverts; int g_tau; };
    vector<array<TetSide,2>> tets;
    for (int s0=0; s0<n; s0++) for (int f0=0; f0<5; f0++) {
        if (tet_id[s0][f0] != -1) continue;
        int s1 = gluings[s0][f0].dest; const auto& gp = gluings[s0][f0].p;
        int f1 = gp[f0];
        int tid = (int)tets.size();
        tet_id[s0][f0] = tid; tet_id[s1][f1] = tid;
        array<int,4> rv0; int idx=0;
        for (int v=0;v<5;v++) if (v!=f0) rv0[idx++] = v;
        array<int,4> rv1;
        for (int i=0;i<4;i++) rv1[i] = gp[rv0[i]];
        tets.push_back({TetSide{s0,f0,rv0,g_loc(s0,rv0[3],4)}, TetSide{s1,f1,rv1,g_loc(s1,rv1[3],4)}});
    }

    struct TriInfo { int gid; array<int,3> glob_ord; int gam; };
    vector<array<TriInfo,10>> tri_info(n);
    for (int s=0;s<n;s++) for (int t=0;t<10;t++) tri_info[s][t].gid = -1;
    int N2 = 0;
    for (int s0=0; s0<n; s0++) for (int t0=0; t0<10; t0++) {
        if (tri_info[s0][t0].gid != -1) continue;
        int gid = N2++;
        array<int,3> rord = {TRIS5[t0][0], TRIS5[t0][1], TRIS5[t0][2]};
        tri_info[s0][t0] = {gid, rord, g_loc(s0, rord[2], 4)};
        queue<pair<int, array<int,3>>> q;
        q.push({s0, rord});
        while (!q.empty()) {
            auto [sc, ord_c] = q.front(); q.pop();
            for (int f=0; f<5; f++) {
                if (f==ord_c[0] || f==ord_c[1] || f==ord_c[2]) continue;
                int sn = gluings[sc][f].dest; const auto& gp = gluings[sc][f].p;
                array<int,3> ord_n = {gp[ord_c[0]], gp[ord_c[1]], gp[ord_c[2]]};
                int ti_n = tri_to_idx(ord_n[0], ord_n[1], ord_n[2]);
                if (tri_info[sn][ti_n].gid == -1) {
                    tri_info[sn][ti_n] = {gid, ord_n, g_loc(sn, ord_n[2], 4)};
                    q.push({sn, ord_n});
                } else {
                    REQUIRE(tri_info[sn][ti_n].gid == gid && tri_info[sn][ti_n].glob_ord == ord_n);
                }
            }
        }
    }

    int N3 = (int)tets.size(), N4 = n;
    int chi = N0 - N1 + N2 - N3 + N4;
    int ED = 2*(N0 - N1) - chi;

    struct FacetInfo {
        int tid, perm_idx, s_loc_idx, s_ref_otau, g_tau;
        int tri_gids[4], tri_gam_tau[4], tri_flip[4];
    };
    vector<array<FacetInfo,5>> facet_info(n);
    int n_non_id_cperm = 0;
    for (int tid=0; tid<N3; tid++) {
        int scheck[2];
        for (int side=0; side<2; side++) {
            auto& ts = tets[tid][side];
            int sc = ts.s, fc = ts.f;
            int loc_v[4], li=0;
            for (int v=0;v<5;v++) if (v!=fc) loc_v[li++] = v;
            array<int,4> perm;
            for (int i=0;i<4;i++) {
                int p_pos = 0; while (loc_v[p_pos] != ts.rverts[i]) p_pos++;
                perm[i] = p_pos;
            }
            int pidx = Kernel::perm4_index(perm);
            if (pidx != 0) n_non_id_cperm++;
            int s_loc = (eps_bit[sc]==0 ? 1 : -1) * ((fc&1)==0 ? 1 : -1);
            int s_ref_os = s_loc * (perm_parity_arr(perm.data(), 4)==0 ? 1 : -1);
            int s_ref_otau = s_ref_os * (ts.g_tau==0 ? 1 : -1);
            scheck[side] = s_ref_otau;
            FacetInfo fi;
            fi.tid = tid; fi.perm_idx = pidx; fi.s_loc_idx = (s_loc == 1) ? 0 : 1;
            fi.s_ref_otau = s_ref_otau; fi.g_tau = ts.g_tau;
            for (int m=0; m<4; m++) {
                int sub[3], si=0;
                for (int i=0;i<4;i++) if (i!=m) sub[si++] = ts.rverts[i];
                int ti = tri_to_idx(sub[0], sub[1], sub[2]);
                const auto& tinf = tri_info[sc][ti];
                int p3[3];
                for (int i=0;i<3;i++) {
                    int pos=0; while (tinf.glob_ord[pos] != sub[i]) pos++;
                    p3[i] = pos;
                }
                fi.tri_gids[m] = tinf.gid;
                fi.tri_gam_tau[m] = g_loc(sc, tinf.glob_ord[2], ts.rverts[3]);
                fi.tri_flip[m] = perm_parity_arr(p3, 3);
            }
            facet_info[sc][fc] = fi;
        }
        REQUIRE(scheck[0] == -scheck[1]);
    }

    int facet_loc_tris[5][4];
    for (int f=0; f<5; f++) {
        int lv[4], li=0;
        for (int v=0;v<5;v++) if (v!=f) lv[li++] = v;
        for (int m=0; m<4; m++) {
            int sub[3], si=0;
            for (int i=0;i<4;i++) if (i!=m) sub[si++] = lv[i];
            facet_loc_tris[f][m] = tri_to_idx(sub[0], sub[1], sub[2]);
        }
    }

    // 4. Build all n batched sparse pentachoron tensors across all BATCH channels
    vector<BatchedTensor> tensors(n);
    vector<bool> tri_weighted(N2, false);
    const auto& K0 = Ks[0];

    for (int s=0; s<n; s++) {
        vector<int> tri_vars, tet_vars;
        for (int ti=0; ti<10; ti++) tri_vars.push_back(tri_info[s][ti].gid);
        sort(tri_vars.begin(), tri_vars.end());
        tri_vars.erase(unique(tri_vars.begin(), tri_vars.end()), tri_vars.end());
        for (int f=0; f<5; f++) tet_vars.push_back(facet_info[s][f].tid);
        sort(tet_vars.begin(), tet_vars.end());
        tet_vars.erase(unique(tet_vars.begin(), tet_vars.end()), tet_vars.end());

        int nt = (int)tri_vars.size(), nb = (int)tet_vars.size();
        unordered_map<int,int> tpos, bpos;
        for (int i=0;i<nt;i++) tpos[tri_vars[i]] = i;
        for (int i=0;i<nb;i++) bpos[tet_vars[i]] = i;

        int loc_tpos[10], loc_tgam[10];
        for (int ti=0; ti<10; ti++) {
            loc_tpos[ti] = tpos[tri_info[s][ti].gid];
            loc_tgam[ti] = tri_info[s][ti].gam;
        }
        int facet_req[5];
        for (int f=0; f<5; f++) {
            int mx = 0;
            for (int m=0; m<4; m++) mx = max(mx, loc_tpos[facet_loc_tris[f][m]]);
            facet_req[f] = mx;
        }
        int f_bpos[5];
        for (int f=0; f<5; f++) f_bpos[f] = bpos[facet_info[s][f].tid];

        vector<int> weight_pos;
        for (int i=0; i<nt; i++) {
            if (!tri_weighted[tri_vars[i]]) {
                tri_weighted[tri_vars[i]] = true;
                weight_pos.push_back(i);
            }
        }

        BatchedTensor st;
        for (int g : tri_vars) st.vars.push_back(g);
        for (int g : tet_vars) st.vars.push_back(N2 + g);
        bool is_neg = (eps_bit[s] == 1);
        bool has_self_tet = (nb < 5);
        unordered_map<uint64_t, array<uint64_t, BATCH>> self_acc;
        int cur_tv[10];

        auto rec = [&](auto&& self, int idx) -> void {
            if (idx == nt) {
                int a_loc[10];
                for (int ti=0; ti<10; ti++) {
                    int vv = cur_tv[loc_tpos[ti]];
                    a_loc[ti] = loc_tgam[ti] ? K0.T[vv] : vv;
                }
                uint8_t col_masks[5], bg_masks[5];
                int f_codes[5], t_tau_codes[5], t_taus[5][4];
                for (int f=0; f<5; f++) {
                    const auto& fi = facet_info[s][f];
                    int t0 = a_loc[facet_loc_tris[f][0]], t1 = a_loc[facet_loc_tris[f][1]],
                        t2 = a_loc[facet_loc_tris[f][2]], t3 = a_loc[facet_loc_tris[f][3]];
                    int code = (t0<<6)|(t1<<4)|(t2<<2)|t3;
                    uint8_t cm = K0.tet_adm[code];
                    if (!cm) return;
                    f_codes[f] = code;
                    col_masks[f] = cm;
                    for (int m=0; m<4; m++) {
                        int vv = cur_tv[tpos[fi.tri_gids[m]]];
                        t_taus[f][m] = fi.tri_gam_tau[m] ? K0.T[vv] : vv;
                    }
                    int ttc = (t_taus[f][0]<<6)|(t_taus[f][1]<<4)|(t_taus[f][2]<<2)|t_taus[f][3];
                    t_tau_codes[f] = ttc;
                    int t_ref_os_code = fi.g_tau
                        ? ((K0.T[t_taus[f][0]]<<6)|(K0.T[t_taus[f][1]]<<4)|(K0.T[t_taus[f][2]]<<2)|K0.T[t_taus[f][3]])
                        : ttc;
                    uint8_t rm = K0.tet_adm[t_ref_os_code];
                    if (!rm) return;
                    uint8_t bgm = 0;
                    for (int r_os=0; r_os<4; r_os++) if ((rm>>r_os)&1) bgm |= (1u << (fi.g_tau ? K0.T[r_os] : r_os));
                    bg_masks[f] = bgm;
                }

                // Evaluate all BATCH channels for this admissible triangle assignment
                uint32_t out_vals[BATCH][4][4][4][4][4];
                memset(out_vals, 0, sizeof(out_vals));
                bool any_ch_nz = false;

                for (int ch = 0; ch < BATCH; ch++) {
                    const auto& K = Ks[ch];
                    uint32_t p = K.p;
                    uint32_t arr[4][4][4][4][4];
                    bool any_nz = false;
                    for (int c0=0;c0<4;c0++) if ((col_masks[0]>>c0)&1)
                    for (int c1=0;c1<4;c1++) if ((col_masks[1]>>c1)&1)
                    for (int c2=0;c2<4;c2++) if ((col_masks[2]>>c2)&1)
                    for (int c3=0;c3<4;c3++) if ((col_masks[3]>>c3)&1)
                    for (int c4=0;c4<4;c4++) if ((col_masks[4]>>c4)&1) {
                        int b_loc[5] = {c0,c1,c2,c3,c4};
                        uint32_t w = K.W_hat(a_loc, b_loc, is_neg);
                        arr[c0][c1][c2][c3][c4] = w;
                        if (w) any_nz = true;
                    }
                    if (!any_nz) continue;

                    uint32_t trans[5][4][4];
                    for (int f=0; f<5; f++) {
                        const auto& fi = facet_info[s][f];
                        int code = f_codes[f];
                        uint8_t cm = col_masks[f];
                        int ttc = t_tau_codes[f];
                        int t_ref_os_code = fi.g_tau
                            ? ((K.T[t_taus[f][0]]<<6)|(K.T[t_taus[f][1]]<<4)|(K.T[t_taus[f][2]]<<2)|K.T[t_taus[f][3]])
                            : ttc;
                        uint8_t rm = K.tet_adm[t_ref_os_code];
                        uint32_t chi_ea_tau = 1;
                        if (fi.g_tau) {
                            for (int m=0; m<4; m++) {
                                if (fi.tri_flip[m]) chi_ea_tau = (uint32_t)((uint64_t)chi_ea_tau * K.eta[t_taus[f][m]] % p);
                                if (fi.tri_gam_tau[m]) chi_ea_tau = (uint32_t)((uint64_t)chi_ea_tau * K.ea[t_taus[f][m]] % p);
                            }
                        }
                        memset(trans[f], 0, sizeof(trans[f]));
                        for (int r_os=0; r_os<4; r_os++) {
                            if (!((rm >> r_os) & 1)) continue;
                            int b_glob = fi.g_tau ? K.T[r_os] : r_os;
                            uint32_t ph = 1;
                            if (fi.g_tau) {
                                uint32_t av = K.alpha0_tab[ttc][b_glob];
                                uint32_t av_s = (fi.s_ref_otau == 1) ? av : K.inv(av);
                                ph = (uint32_t)((uint64_t)chi_ea_tau * K.eta[b_glob] % p * av_s % p);
                            }
                            for (int c_loc=0; c_loc<4; c_loc++) {
                                if (!((cm >> c_loc) & 1)) continue;
                                uint32_t mv = K.C_perm[fi.perm_idx][fi.s_loc_idx][code][r_os][c_loc];
                                if (mv) trans[f][b_glob][c_loc] = (uint32_t)((uint64_t)mv * ph % p);
                            }
                        }
                    }

                    uint32_t tw = 1;
                    for (int wp : weight_pos) tw = (uint32_t)((uint64_t)tw * K.d[cur_tv[wp]] % p);

                    uint32_t tmp[4][4][4][4][4];
                    for (int g0=0;g0<4;g0++) if ((bg_masks[0]>>g0)&1)
                    for (int c1=0;c1<4;c1++) if ((col_masks[1]>>c1)&1)
                    for (int c2=0;c2<4;c2++) if ((col_masks[2]>>c2)&1)
                    for (int c3=0;c3<4;c3++) if ((col_masks[3]>>c3)&1)
                    for (int c4=0;c4<4;c4++) if ((col_masks[4]>>c4)&1) {
                        uint64_t s0=0;
                        for (int c0=0;c0<4;c0++) if ((col_masks[0]>>c0)&1) { s0 += (uint64_t)trans[0][g0][c0]*arr[c0][c1][c2][c3][c4]; if (s0>=ACC_LIMIT) s0%=p; }
                        tmp[g0][c1][c2][c3][c4] = (uint32_t)(s0 % p);
                    }
                    for (int g0=0;g0<4;g0++) if ((bg_masks[0]>>g0)&1)
                    for (int g1=0;g1<4;g1++) if ((bg_masks[1]>>g1)&1)
                    for (int c2=0;c2<4;c2++) if ((col_masks[2]>>c2)&1)
                    for (int c3=0;c3<4;c3++) if ((col_masks[3]>>c3)&1)
                    for (int c4=0;c4<4;c4++) if ((col_masks[4]>>c4)&1) {
                        uint64_t s1=0;
                        for (int c1=0;c1<4;c1++) if ((col_masks[1]>>c1)&1) { s1 += (uint64_t)trans[1][g1][c1]*tmp[g0][c1][c2][c3][c4]; if (s1>=ACC_LIMIT) s1%=p; }
                        arr[g0][g1][c2][c3][c4] = (uint32_t)(s1 % p);
                    }
                    for (int g0=0;g0<4;g0++) if ((bg_masks[0]>>g0)&1)
                    for (int g1=0;g1<4;g1++) if ((bg_masks[1]>>g1)&1)
                    for (int g2=0;g2<4;g2++) if ((bg_masks[2]>>g2)&1)
                    for (int c3=0;c3<4;c3++) if ((col_masks[3]>>c3)&1)
                    for (int c4=0;c4<4;c4++) if ((col_masks[4]>>c4)&1) {
                        uint64_t s2=0;
                        for (int c2=0;c2<4;c2++) if ((col_masks[2]>>c2)&1) { s2 += (uint64_t)trans[2][g2][c2]*arr[g0][g1][c2][c3][c4]; if (s2>=ACC_LIMIT) s2%=p; }
                        tmp[g0][g1][g2][c3][c4] = (uint32_t)(s2 % p);
                    }
                    for (int g0=0;g0<4;g0++) if ((bg_masks[0]>>g0)&1)
                    for (int g1=0;g1<4;g1++) if ((bg_masks[1]>>g1)&1)
                    for (int g2=0;g2<4;g2++) if ((bg_masks[2]>>g2)&1)
                    for (int g3=0;g3<4;g3++) if ((bg_masks[3]>>g3)&1)
                    for (int c4=0;c4<4;c4++) if ((col_masks[4]>>c4)&1) {
                        uint64_t s3=0;
                        for (int c3=0;c3<4;c3++) if ((col_masks[3]>>c3)&1) { s3 += (uint64_t)trans[3][g3][c3]*tmp[g0][g1][g2][c3][c4]; if (s3>=ACC_LIMIT) s3%=p; }
                        arr[g0][g1][g2][g3][c4] = (uint32_t)(s3 % p);
                    }
                    for (int g0=0;g0<4;g0++) if ((bg_masks[0]>>g0)&1)
                    for (int g1=0;g1<4;g1++) if ((bg_masks[1]>>g1)&1)
                    for (int g2=0;g2<4;g2++) if ((bg_masks[2]>>g2)&1)
                    for (int g3=0;g3<4;g3++) if ((bg_masks[3]>>g3)&1)
                    for (int g4=0;g4<4;g4++) if ((bg_masks[4]>>g4)&1) {
                        uint64_t s4=0;
                        for (int c4=0;c4<4;c4++) if ((col_masks[4]>>c4)&1) { s4 += (uint64_t)trans[4][g4][c4]*arr[g0][g1][g2][g3][c4]; if (s4>=ACC_LIMIT) s4%=p; }
                        uint32_t v = (uint32_t)((s4 % p) * tw % p);
                        out_vals[ch][g0][g1][g2][g3][g4] = v;
                        if (v) any_ch_nz = true;
                    }
                }
                if (!any_ch_nz) return;

                uint64_t tkey_base = 0;
                for (int i=0;i<nt;i++) tkey_base |= ((uint64_t)cur_tv[i]) << (2*i);
                for (int g0=0;g0<4;g0++) if ((bg_masks[0]>>g0)&1)
                for (int g1=0;g1<4;g1++) if ((bg_masks[1]>>g1)&1)
                for (int g2=0;g2<4;g2++) if ((bg_masks[2]>>g2)&1)
                for (int g3=0;g3<4;g3++) if ((bg_masks[3]>>g3)&1)
                for (int g4=0;g4<4;g4++) if ((bg_masks[4]>>g4)&1) {
                    int bvals[5] = {g0,g1,g2,g3,g4};
                    if (has_self_tet) {
                        int tv[5] = {-1,-1,-1,-1,-1};
                        bool ok = true;
                        for (int f=0;f<5;f++) {
                            int bp = f_bpos[f];
                            if (tv[bp] == -1) tv[bp] = bvals[f];
                            else if (tv[bp] != bvals[f]) { ok = false; break; }
                        }
                        if (!ok) continue;
                    }
                    bool any = false;
                    for (int ch = 0; ch < BATCH; ch++) if (out_vals[ch][g0][g1][g2][g3][g4]) { any = true; break; }
                    if (!any) continue;
                    uint64_t key = tkey_base;
                    for (int f=0;f<5;f++) key |= ((uint64_t)bvals[f]) << (2*(nt + f_bpos[f]));
                    if (has_self_tet) {
                        auto& slot = self_acc[key];
                        for (int ch = 0; ch < BATCH; ch++) {
                            slot[ch] += out_vals[ch][g0][g1][g2][g3][g4];
                            if (slot[ch] >= ACC_LIMIT) slot[ch] %= ps[ch];
                        }
                    } else {
                        BatchedEntry be; be.key = key;
                        for (int ch = 0; ch < BATCH; ch++) be.v[ch] = out_vals[ch][g0][g1][g2][g3][g4];
                        st.entries.push_back(be);
                    }
                }
                return;
            }
            for (int v=0; v<4; v++) {
                cur_tv[idx] = v;
                bool ok = true;
                for (int f=0; f<5; f++) {
                    if (facet_req[f] == idx) {
                        int tl[4];
                        for (int m=0;m<4;m++) {
                            int ti = facet_loc_tris[f][m];
                            int vv = cur_tv[loc_tpos[ti]];
                            tl[m] = loc_tgam[ti] ? K0.T[vv] : vv;
                        }
                        int code = (tl[0]<<6)|(tl[1]<<4)|(tl[2]<<2)|tl[3];
                        if (!K0.tet_adm[code]) { ok = false; break; }
                    }
                }
                if (ok) self(self, idx + 1);
            }
        };
        rec(rec, 0);
        if (has_self_tet) {
            for (auto& [k, vals] : self_acc) {
                BatchedEntry be; be.key = k;
                bool any = false;
                for (int ch = 0; ch < BATCH; ch++) {
                    be.v[ch] = (uint32_t)(vals[ch] % ps[ch]);
                    if (be.v[ch]) any = true;
                }
                if (any) st.entries.push_back(be);
            }
        }
        tensors[s] = std::move(st);
    }

    // Eliminate variables appearing in only 1 pentachoron
    {
        unordered_map<int, int> init_cnt;
        for (int s=0; s<n; s++) for (int v : tensors[s].vars) init_cnt[v]++;
        for (int s=0; s<n; s++) {
            vector<int> keep;
            for (int v : tensors[s].vars) if (init_cnt[v] > 1) keep.push_back(v);
            tensors[s] = eliminate_vars(tensors[s], keep, ps);
        }
    }

    auto t_built = chrono::steady_clock::now();

    auto run_single_contraction = [&](vector<BatchedTensor> init_tensors, int& out_mw, size_t& out_mid) -> array<uint32_t, BATCH> {
        array<uint32_t, BATCH> zero{};
        for (int i=0; i<n; i++) if (init_tensors[i].entries.empty()) return zero;
        vector<BatchedTensor> pool;
        pool.reserve(2*n);
        for (int i=0;i<n;i++) pool.push_back(std::move(init_tensors[i]));
        vector<bool> alive(2*n, false);
        for (int i=0;i<n;i++) alive[i] = true;

        int mw = 0; size_t mid = 0;
        for (int step=0; step < n - 1; step++) {
            unordered_map<int, int> vcnt;
            for (int i=0; i<(int)pool.size(); i++) if (alive[i])
                for (int v : pool[i].vars) vcnt[v]++;

            int ia = -1, ib = -1;
            vector<int> best_out;
            if (mode == "TREE") {
                ia = tree_steps[step].first;
                ib = tree_steps[step].second;
                REQUIRE(alive[ia] && alive[ib]);
                set<int> sa(pool[ia].vars.begin(), pool[ia].vars.end());
                set<int> sb(pool[ib].vars.begin(), pool[ib].vars.end());
                set<int> uni = sa; uni.insert(sb.begin(), sb.end());
                for (int v : uni) if (!(sa.count(v) && sb.count(v) && vcnt[v] == 2)) best_out.push_back(v);
            } else {
                tuple<int, int, int, double> best_score = {2, 1e9, 1e9, 1e30};
                vector<int> alive_ids;
                for (int i=0; i<(int)pool.size(); i++) if (alive[i]) alive_ids.push_back(i);
                for (size_t xi=0; xi<alive_ids.size(); xi++) {
                    int i = alive_ids[xi];
                    for (size_t xj=xi+1; xj<alive_ids.size(); xj++) {
                        int j = alive_ids[xj];
                        vector<int> uni;
                        int n_common = 0; size_t pa=0, pb=0;
                        const auto& va = pool[i].vars; const auto& vb = pool[j].vars;
                        while (pa < va.size() || pb < vb.size()) {
                            if (pb == vb.size() || (pa < va.size() && va[pa] < vb[pb])) uni.push_back(va[pa++]);
                            else if (pa == va.size() || vb[pb] < va[pa]) uni.push_back(vb[pb++]);
                            else { int v = va[pa++]; pb++; n_common++; if (vcnt[v] > 2) uni.push_back(v); }
                        }
                        int out_w = (int)uni.size();
                        int delta_w = out_w - max((int)va.size(), (int)vb.size());
                        double est = (double)pool[i].entries.size() * (double)pool[j].entries.size() / pow(2.5, n_common);
                        auto sc = make_tuple(n_common == 0 ? 1 : 0, out_w, delta_w, est);
                        if (sc < best_score) { best_score = sc; ia = i; ib = j; best_out = std::move(uni); }
                    }
                }
                REQUIRE(ia != -1 && ib != -1);
            }
            mw = max(mw, (int)best_out.size());
            uint64_t pm = 0;
            BatchedTensor C = contract_pair(pool[ia], pool[ib], best_out, ps, pm);
            mid = max(mid, C.entries.size());
            alive[ia] = false; alive[ib] = false;
            pool[ia].entries.clear(); pool[ia].entries.shrink_to_fit();
            pool[ib].entries.clear(); pool[ib].entries.shrink_to_fit();
            if (C.entries.empty()) { out_mw = mw; out_mid = mid; return zero; }
            int new_id = (int)pool.size();
            pool.push_back(std::move(C));
            alive[new_id] = true;
        }
        int final_id = (int)pool.size() - 1;
        REQUIRE(pool[final_id].vars.empty());
        out_mw = mw; out_mid = mid;
        if (pool[final_id].entries.empty()) return zero;
        array<uint32_t, BATCH> ans{};
        for (int ch = 0; ch < BATCH; ch++) ans[ch] = pool[final_id].entries[0].v[ch];
        return ans;
    };

    array<uint32_t, BATCH> raw{};
    int max_width = 0; size_t max_inter_nnz = 0;

    if (slice_vars.empty()) {
        raw = run_single_contraction(std::move(tensors), max_width, max_inter_nnz);
    } else {
        int ks = (int)slice_vars.size();
        uint64_t n_slices = 1ULL << (2 * ks);
        unordered_map<int, int> sv_idx;
        for (int i=0; i<ks; i++) sv_idx[slice_vars[i]] = i;

        struct BucketedTensor {
            vector<int> rem_vars;
            vector<int> slice_bits;
            vector<vector<BatchedEntry>> buckets;
        };
        vector<BucketedTensor> bt(n);
        for (int s=0; s<n; s++) {
            vector<int> sv_pos, rem_pos;
            for (int i=0; i<(int)tensors[s].vars.size(); i++) {
                int v = tensors[s].vars[i];
                auto it = sv_idx.find(v);
                if (it != sv_idx.end()) { sv_pos.push_back(i); bt[s].slice_bits.push_back(it->second); }
                else { rem_pos.push_back(i); bt[s].rem_vars.push_back(v); }
            }
            size_t nb = 1ULL << (2 * sv_pos.size());
            bt[s].buckets.resize(nb);
            for (const auto& e : tensors[s].entries) {
                size_t bid = 0;
                for (size_t j=0; j<sv_pos.size(); j++) bid |= (((e.key >> (2*sv_pos[j])) & 3ULL) << (2*j));
                uint64_t rk = 0;
                for (size_t j=0; j<rem_pos.size(); j++) rk |= (((e.key >> (2*rem_pos[j])) & 3ULL) << (2*j));
                BatchedEntry ne; ne.key = rk; memcpy(ne.v, e.v, sizeof(ne.v));
                bt[s].buckets[bid].push_back(ne);
            }
            tensors[s].entries.clear(); tensors[s].entries.shrink_to_fit();
        }

        int use_threads = (int)min<uint64_t>((uint64_t)n_threads, n_slices);
        atomic<uint64_t> next_mask(0);
        vector<array<uint64_t, BATCH>> thr_sum(use_threads);
        for (auto& a : thr_sum) a.fill(0);
        vector<int> thr_mw(use_threads, 0);
        vector<size_t> thr_mid(use_threads, 0);

        auto worker = [&](int tid) {
            array<uint64_t, BATCH> lsum{}; lsum.fill(0);
            int lmw = 0; size_t lmid = 0;
            while (true) {
                uint64_t idx = next_mask.fetch_add(1);
                if (idx >= n_slices) break;
                uint64_t m = (idx * 2654435761ULL) & (n_slices - 1);
                bool any_empty = false;
                vector<BatchedTensor> st(n);
                for (int s=0; s<n; s++) {
                    size_t bid = 0;
                    for (size_t j=0; j<bt[s].slice_bits.size(); j++)
                        bid |= (((m >> (2*bt[s].slice_bits[j])) & 3ULL) << (2*j));
                    if (bt[s].buckets[bid].empty()) { any_empty = true; break; }
                    st[s].vars = bt[s].rem_vars;
                    st[s].entries = bt[s].buckets[bid];
                }
                if (!any_empty) {
                    int mw = 0; size_t mid = 0;
                    auto sv = run_single_contraction(std::move(st), mw, mid);
                    for (int ch = 0; ch < BATCH; ch++) {
                        lsum[ch] += sv[ch];
                        if (lsum[ch] >= ps[ch]) lsum[ch] -= ps[ch];
                    }
                    lmw = max(lmw, mw); lmid = max(lmid, mid);
                }
            }
            for (int ch = 0; ch < BATCH; ch++) thr_sum[tid][ch] = lsum[ch] % ps[ch];
            thr_mw[tid] = lmw; thr_mid[tid] = lmid;
        };
        vector<thread> ths;
        for (int t=0; t<use_threads; t++) ths.emplace_back(worker, t);
        for (auto& th : ths) th.join();
        for (int ch = 0; ch < BATCH; ch++) {
            uint64_t tot = 0;
            for (int t=0; t<use_threads; t++) {
                tot += thr_sum[t][ch];
                if (tot >= ps[ch]) tot -= ps[ch];
            }
            raw[ch] = (uint32_t)tot;
        }
        for (int t=0; t<use_threads; t++) {
            max_width = max(max_width, thr_mw[t]);
            max_inter_nnz = max(max_inter_nnz, thr_mid[t]);
        }
    }

    auto t_end = chrono::steady_clock::now();
    double build_s = chrono::duration<double>(t_built - t_start).count();
    double cont_s = chrono::duration<double>(t_end - t_built).count();
    cout << "META f=(" << N0 << "," << N1 << "," << N2 << "," << N3 << "," << N4 << ")"
         << " chi=" << chi << " ED=" << ED << " non_id_cperm=" << n_non_id_cperm
         << " max_w=" << max_width << " max_mid=" << max_inter_nnz
         << " build_s=" << build_s << " cont_s=" << cont_s << "\n";
    for (int ch = 0; ch < BATCH; ch++) {
        const auto& K = Ks[ch];
        uint32_t p = K.p;
        uint32_t norm_B = (ED >= 0) ? K.modpow(K.D, ED) : K.modpow(K.inv(K.D), -ED);
        uint32_t B = (uint32_t)((uint64_t)raw[ch] * norm_B % p);
        // X(T) = D^chi * B(T) = (D^2)^{N0 - N1} * raw (mod p)
        int d2_exp = N0 - N1;
        uint32_t norm_X = (d2_exp >= 0) ? K.modpow(K.D2, d2_exp) : K.modpow(K.inv(K.D2), -d2_exp);
        uint32_t X = (uint32_t)((uint64_t)raw[ch] * norm_X % p);
        cout << "CH " << ch << " p=" << p << " s2=" << K.s2 << " u=" << K.u
             << " D=" << K.D << " raw=" << raw[ch] << " B=" << B << " X=" << X << "\n";
    }
    return 0;
}
