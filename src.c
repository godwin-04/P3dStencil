/*
 * Assignment 2
 * -------------
 * Parallel 3D stencil computation using MPI.
 *
 * Description:
 * - The 3D domain is decomposed across processes in a px × py × pz grid.
 * - Each process holds a sub-block of size nx × ny × nz.
 * - Halo exchange is performed with 6 neighboring processes.
 * - A d-point stencil (radius r) is applied iteratively for T timesteps.
 * - After each timestep, isovalue crossings along grid edges are counted.
 *
 * Output:
 * - For each timestep: global isovalue edge counts (per field)
 * - At the end: total execution time (maximum across all ranks)
 *
 * Inputs:
 *   d        : stencil size (must satisfy d = 1 + 6r)
 *   ppn      : processes per node
 *   px,py,pz : process grid dimensions
 *   nx,ny,nz : local grid size per process
 *   T        : number of timesteps
 *   seed     : random seed for initialization
 *   F        : number of fields
 *   isovalue : threshold for edge crossing
 */

#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Check if the isovalue lies between two values */
#define EDGE_ISO(a,b,iso)  (((a) <= (iso) && (iso) <= (b)) || ((b) <= (iso) && (iso) <= (a)))

int main(int argc, char *argv[])
{
    /* ---------------- MPI setup ---------------- */
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* ---------------- input parsing ---------------- */
    if (argc != 13) {
        if (!rank)
            fprintf(stderr,"Usage: %s d ppn px py pz nx ny nz T seed F isovalue\n",argv[0]);
        MPI_Finalize(); return 1;
    }

    int d,ppn,px,py,pz,nx,ny,nz,T,seed,F;
    double isovalue;

    d   =atoi(argv[1]);  
    ppn =atoi(argv[2]);
    px  =atoi(argv[3]);  
    py  =atoi(argv[4]);  
    pz  =atoi(argv[5]);
    nx  =atoi(argv[6]);  
    ny  =atoi(argv[7]);  
    nz  =atoi(argv[8]);
    T   =atoi(argv[9]);  
    seed=atoi(argv[10]);
    F   =atoi(argv[11]); 
    isovalue=atof(argv[12]);

    (void)ppn; /* not used */

    /* ---------------- validation ---------------- */
    if (size!=px*py*pz || F<=0 || nx<=0 || ny<=0 || nz<=0 || T<0
        || d<1 || (d-1)%6!=0) {
        if (!rank) fprintf(stderr,"Invalid input.\n");
        MPI_Finalize(); return 1;
    }

    const int r = (d-1)/6;

    if (r<=0 || r>=nx || r>=ny || r>=nz) {
        if (!rank) fprintf(stderr,"r out of range.\n");
        MPI_Finalize(); return 1;
    }

    const double inv_d = 1.0 / (1.0 + 6.0 * r);

    /* ---------------- process coordinates ---------------- */
    const int cx = rank % px;
    const int cy = (rank / px) % py;
    const int cz = rank / (px * py);

    /* Neighbor ranks (or -1 if boundary) */
    const int nbE = (cx<px-1) ? rank+1      : -1;
    const int nbW = (cx>0)    ? rank-1      : -1;
    const int nbN = (cy>0)    ? rank-px     : -1;
    const int nbS = (cy<py-1) ? rank+px     : -1;
    const int nbF = (cz>0)    ? rank-px*py  : -1;
    const int nbB = (cz<pz-1) ? rank+px*py  : -1;

    /* ---------------- grid sizes ---------------- */
    const int nynz = ny * nz;
    const int N    = nx * nynz;

    /* Halo sizes */
    const long long hX = (long long)r * ny * nz;
    const long long hY = (long long)nx * r * nz;
    const long long hZ = (long long)nx * ny * r;

    /* ---------------- memory allocation ---------------- */
    double *data     = (double*)malloc((size_t)F * N * sizeof(double));
    double *new_data = (double*)malloc((size_t)F * N * sizeof(double));

    /* Send/receive buffers for halos */
    double *sE = (double*)malloc((size_t)F * hX * sizeof(double));
    double *rE = (double*)malloc((size_t)F * hX * sizeof(double));
    double *sW = (double*)malloc((size_t)F * hX * sizeof(double));
    double *rW = (double*)malloc((size_t)F * hX * sizeof(double));

    double *sS = (double*)malloc((size_t)F * hY * sizeof(double));
    double *rS = (double*)malloc((size_t)F * hY * sizeof(double));
    double *sN = (double*)malloc((size_t)F * hY * sizeof(double));
    double *rN = (double*)malloc((size_t)F * hY * sizeof(double));

    double *sB = (double*)malloc((size_t)F * hZ * sizeof(double));
    double *rB = (double*)malloc((size_t)F * hZ * sizeof(double));
    double *sFr= (double*)malloc((size_t)F * hZ * sizeof(double));
    double *rFr= (double*)malloc((size_t)F * hZ * sizeof(double));

    long long *lcnt = (long long*)malloc((size_t)F * sizeof(long long));
    long long *gcnt = (long long*)malloc((size_t)F * sizeof(long long));

    if (!data||!new_data||!sE||!rE||!sW||!rW||!sS||!rS||!sN||!rN||
        !sB||!rB||!sFr||!rFr||!lcnt||!gcnt){
        fprintf(stderr,"Rank %d: malloc failed\n",rank);
        MPI_Abort(MPI_COMM_WORLD,2);
    }

    /* ---------------- initialization ---------------- */
    srand(seed);

    for (int f=0; f<F; ++f) {
        double *cur = data + (size_t)f * N;
        for (int i=0; i<N; ++i)
            cur[i] = (double)rand() * (rank+1) / (110426.0 + f + i);
    }

    memset(new_data, 0, (size_t)F * N * sizeof(double));

    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();

    /* ===================================================== */
    /*                 MAIN TIME ITERATIONS                  */
    /* ===================================================== */
    for (int t=0; t<T; ++t) {

        /* --------- pack halo regions --------- */
        /* Copies boundary layers into send buffers */
        for (int f=0; f<F; ++f) {
            const double *cur = data + (size_t)f * N;
            double *bW = sW + (size_t)f * hX, *bE = sE + (size_t)f * hX;
            double *bN = sN + (size_t)f * hY, *bS = sS + (size_t)f * hY;
            double *bFr= sFr+ (size_t)f * hZ, *bB = sB + (size_t)f * hZ;

            for (int off=0; off<r; ++off) {
                memcpy(bW + (size_t)off * nynz, cur + (size_t)off * nynz,
                       (size_t)nynz * sizeof(double));
                memcpy(bE + (size_t)off * nynz, cur + (size_t)(nx-1-off) * nynz,
                       (size_t)nynz * sizeof(double));
            }

            for (int off=0; off<r; ++off) {
                int jN = off, jS = ny-1-off;
                for (int i=0; i<nx; ++i) {
                    memcpy(bN + (size_t)off*nx*nz + (size_t)i*nz,
                           cur + (size_t)i*nynz + (size_t)jN*nz,
                           (size_t)nz * sizeof(double));
                    memcpy(bS + (size_t)off*nx*nz + (size_t)i*nz,
                           cur + (size_t)i*nynz + (size_t)jS*nz,
                           (size_t)nz * sizeof(double));
                }
            }

            for (int i=0; i<nx; ++i) {
                for (int j=0; j<ny; ++j) {
                    const double *row = cur + (size_t)i*nynz + (size_t)j*nz;
                    for (int off=0; off<r; ++off) {
                        bFr[(size_t)off*nx*ny + (size_t)i*ny + j] = row[off];
                        bB [(size_t)off*nx*ny + (size_t)i*ny + j] = row[nz-1-off];
                    }
                }
            }
        }

        /* --------- non-blocking communication --------- */
        /* Exchange halos with neighbors using MPI_Isend/Irecv */
        MPI_Request reqs[12]; int rc=0;
        long long cX = (long long)F * hX, cY = (long long)F * hY, cZ = (long long)F * hZ;

        if (nbE != -1) MPI_Irecv(rE, (int)cX, MPI_DOUBLE, nbE, 1, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbW != -1) MPI_Irecv(rW, (int)cX, MPI_DOUBLE, nbW, 0, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbS != -1) MPI_Irecv(rS, (int)cY, MPI_DOUBLE, nbS, 3, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbN != -1) MPI_Irecv(rN, (int)cY, MPI_DOUBLE, nbN, 2, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbB != -1) MPI_Irecv(rB, (int)cZ, MPI_DOUBLE, nbB, 5, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbF != -1) MPI_Irecv(rFr,(int)cZ, MPI_DOUBLE, nbF, 4, MPI_COMM_WORLD, &reqs[rc++]);

        if (nbE != -1) MPI_Isend(sE, (int)cX, MPI_DOUBLE, nbE, 0, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbW != -1) MPI_Isend(sW, (int)cX, MPI_DOUBLE, nbW, 1, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbS != -1) MPI_Isend(sS, (int)cY, MPI_DOUBLE, nbS, 2, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbN != -1) MPI_Isend(sN, (int)cY, MPI_DOUBLE, nbN, 3, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbB != -1) MPI_Isend(sB, (int)cZ, MPI_DOUBLE, nbB, 4, MPI_COMM_WORLD, &reqs[rc++]);
        if (nbF != -1) MPI_Isend(sFr,(int)cZ, MPI_DOUBLE, nbF, 5, MPI_COMM_WORLD, &reqs[rc++]);

        /* --------- stencil computation --------- */
        /* Interior points computed first (no communication needed) */
        if (r == 1) {
            /* Manually unrolled interior stencil for d=7 (r=1) */
            for (int f=0; f<F; ++f) {
                const double * restrict cur = data + (size_t)f * N;
                double * restrict next = new_data + (size_t)f * N;
                const double inv7 = inv_d;  /* = 1.0/7.0 */

                for (int i=1; i<nx-1; ++i) {
                    const double * restrict row_mid  = cur + (size_t)i * nynz;
                    const double * restrict row_west = cur + (size_t)(i-1) * nynz;
                    const double * restrict row_east = cur + (size_t)(i+1) * nynz;
                    for (int j=1; j<ny-1; ++j) {
                        const double * restrict col = row_mid  + (size_t)j * nz;
                        const double * restrict col_west = row_west + (size_t)j * nz;
                        const double * restrict col_east = row_east + (size_t)j * nz;
                        const double * restrict col_north = row_mid  + (size_t)(j-1) * nz;
                        const double * restrict col_south = row_mid  + (size_t)(j+1) * nz;
                        double * restrict dest = next + (size_t)i*nynz + (size_t)j*nz;

                        /* Unroll k-loop by 4 */
                        int k = 1;
                        for (; k+3 < nz-1; k += 4) {
                            double s0 = col[k];
                            s0 += col_west[k];
                            s0 += col_east[k];
                            s0 += col_north[k];
                            s0 += col_south[k];
                            s0 += col[k-1];
                            s0 += col[k+1];
                            dest[k] = s0 * inv7;

                            double s1 = col[k+1];
                            s1 += col_west[k+1];
                            s1 += col_east[k+1];
                            s1 += col_north[k+1];
                            s1 += col_south[k+1];
                            s1 += col[k];
                            s1 += col[k+2];
                            dest[k+1] = s1 * inv7;

                            double s2 = col[k+2];
                            s2 += col_west[k+2];
                            s2 += col_east[k+2];
                            s2 += col_north[k+2];
                            s2 += col_south[k+2];
                            s2 += col[k+1];
                            s2 += col[k+3];
                            dest[k+2] = s2 * inv7;

                            double s3 = col[k+3];
                            s3 += col_west[k+3];
                            s3 += col_east[k+3];
                            s3 += col_north[k+3];
                            s3 += col_south[k+3];
                            s3 += col[k+2];
                            s3 += col[k+4];
                            dest[k+3] = s3 * inv7;
                        }
                        /* Remainder */
                        for (; k < nz-1; ++k) {
                            double s = col[k];
                            s += col_west[k];
                            s += col_east[k];
                            s += col_north[k];
                            s += col_south[k];
                            s += col[k-1];
                            s += col[k+1];
                            dest[k] = s * inv7;
                        }
                    }
                }
            }
        } else {
            /* Generic r>1 interior stencil (same as original efficient code) */
            for (int f=0; f<F; ++f) {
                const double * restrict cur = data + (size_t)f * N;
                double * restrict next = new_data + (size_t)f * N;
                for (int i=r; i<nx-r; ++i) {
                    for (int j=r; j<ny-r; ++j) {
                        const double * restrict row = cur + (size_t)i*nynz + (size_t)j*nz;
                        double * restrict nrow = next + (size_t)i*nynz + (size_t)j*nz;
                        for (int k=r; k<nz-r; ++k) {
                            double s = row[k];
                            for (int o=1; o<=r; ++o) {
                                s += cur[(size_t)(i-o)*nynz + (size_t)j*nz + k];
                                s += cur[(size_t)(i+o)*nynz + (size_t)j*nz + k];
                                s += row[k - (size_t)o*nz];
                                s += row[k + (size_t)o*nz];
                                s += row[k - o];
                                s += row[k + o];
                            }
                            nrow[k] = s * inv_d;
                        }
                    }
                }
            }
        }

        /* --------- wait for halo completion --------- */
        /* Ensures boundary data is available */
        if (rc > 0) MPI_Waitall(rc, reqs, MPI_STATUSES_IGNORE);

        /* --------- boundary computation --------- */
        /* Uses received halo data where needed */
        if (r == 1) {
            /* Fast path for d=7 – each face with unrolled k‑loop */
            for (int f=0; f<F; ++f) {
                const double * restrict cur = data + (size_t)f * N;
                double * restrict next = new_data + (size_t)f * N;
                const double inv7 = inv_d;

                /* X‑low face (i=0) */
                for (int j=0; j<ny; ++j) {
                    for (int k=0; k<nz; ++k) {
                        double s = cur[0*nynz + j*nz + k];
                        int cnt = 1;
                        if (nbW != -1) { s += rW[(size_t)f*hX + j*nz + k]; cnt++; }
                        if (nx>1)      { s += cur[1*nynz + j*nz + k]; cnt++; }
                        if (j>0)       { s += cur[0*nynz + (j-1)*nz + k]; cnt++; }
                        else if (nbN != -1) { s += rN[(size_t)f*hY + 0*nz + k]; cnt++; }
                        if (j+1<ny)    { s += cur[0*nynz + (j+1)*nz + k]; cnt++; }
                        else if (nbS != -1) { s += rS[(size_t)f*hY + 0*nz + k]; cnt++; }
                        if (k>0)       { s += cur[0*nynz + j*nz + (k-1)]; cnt++; }
                        else if (nbF != -1) { s += rFr[(size_t)f*hZ + j*ny + 0]; cnt++; }
                        if (k+1<nz)    { s += cur[0*nynz + j*nz + (k+1)]; cnt++; }
                        else if (nbB != -1) { s += rB[(size_t)f*hZ + j*ny + 0]; cnt++; }
                        next[0*nynz + j*nz + k] = s / cnt;
                    }
                }

                /* X‑high face (i=nx-1) */
                for (int j=0; j<ny; ++j) {
                    for (int k=0; k<nz; ++k) {
                        double s = cur[(nx-1)*nynz + j*nz + k];
                        int cnt = 1;
                        if (nx>1)      { s += cur[(nx-2)*nynz + j*nz + k]; cnt++; }
                        if (nbE != -1) { s += rE[(size_t)f*hX + j*nz + k]; cnt++; }
                        if (j>0)       { s += cur[(nx-1)*nynz + (j-1)*nz + k]; cnt++; }
                        else if (nbN != -1) { s += rN[(size_t)f*hY + 0*nz + k]; cnt++; }
                        if (j+1<ny)    { s += cur[(nx-1)*nynz + (j+1)*nz + k]; cnt++; }
                        else if (nbS != -1) { s += rS[(size_t)f*hY + 0*nz + k]; cnt++; }
                        if (k>0)       { s += cur[(nx-1)*nynz + j*nz + (k-1)]; cnt++; }
                        else if (nbF != -1) { s += rFr[(size_t)f*hZ + j*ny + 0]; cnt++; }
                        if (k+1<nz)    { s += cur[(nx-1)*nynz + j*nz + (k+1)]; cnt++; }
                        else if (nbB != -1) { s += rB[(size_t)f*hZ + j*ny + 0]; cnt++; }
                        next[(nx-1)*nynz + j*nz + k] = s / cnt;
                    }
                }

                /* Y‑low face (j=0), i interior only */
                for (int i=1; i<nx-1; ++i) {
                    for (int k=0; k<nz; ++k) {
                        double s = cur[i*nynz + 0*nz + k];
                        int cnt = 1 + 2;  // self + x neighbours
                        s += cur[(i-1)*nynz + 0*nz + k];
                        s += cur[(i+1)*nynz + 0*nz + k];
                        if (nbN != -1) { s += rN[(size_t)f*hY + i*nz + k]; cnt++; }
                        s += cur[i*nynz + 1*nz + k]; cnt++;
                        if (k>0)       { s += cur[i*nynz + 0*nz + (k-1)]; cnt++; }
                        else if (nbF != -1) { s += rFr[(size_t)f*hZ + i*ny + 0]; cnt++; }
                        if (k+1<nz)    { s += cur[i*nynz + 0*nz + (k+1)]; cnt++; }
                        else if (nbB != -1) { s += rB[(size_t)f*hZ + i*ny + 0]; cnt++; }
                        next[i*nynz + 0*nz + k] = s / cnt;
                    }
                }

                /* Y‑high face (j=ny-1), i interior only */
                for (int i=1; i<nx-1; ++i) {
                    for (int k=0; k<nz; ++k) {
                        double s = cur[i*nynz + (ny-1)*nz + k];
                        int cnt = 1 + 2 + 1; // self + x neighbours + y- (local)
                        s += cur[(i-1)*nynz + (ny-1)*nz + k];
                        s += cur[(i+1)*nynz + (ny-1)*nz + k];
                        s += cur[i*nynz + (ny-2)*nz + k];
                        if (nbS != -1) { s += rS[(size_t)f*hY + i*nz + k]; cnt++; }
                        if (k>0)       { s += cur[i*nynz + (ny-1)*nz + (k-1)]; cnt++; }
                        else if (nbF != -1) { s += rFr[(size_t)f*hZ + i*ny + (ny-1)]; cnt++; }
                        if (k+1<nz)    { s += cur[i*nynz + (ny-1)*nz + (k+1)]; cnt++; }
                        else if (nbB != -1) { s += rB[(size_t)f*hZ + i*ny + (ny-1)]; cnt++; }
                        next[i*nynz + (ny-1)*nz + k] = s / cnt;
                    }
                }

                /* Z‑low face (k=0), i,j interior only */
                for (int i=1; i<nx-1; ++i) {
                    for (int j=1; j<ny-1; ++j) {
                        double s = cur[i*nynz + j*nz + 0];
                        int cnt = 1 + 4; // self + x + y neighbours
                        s += cur[(i-1)*nynz + j*nz + 0];
                        s += cur[(i+1)*nynz + j*nz + 0];
                        s += cur[i*nynz + (j-1)*nz + 0];
                        s += cur[i*nynz + (j+1)*nz + 0];
                        if (nbF != -1) { s += rFr[(size_t)f*hZ + i*ny + j]; cnt++; }
                        s += cur[i*nynz + j*nz + 1]; cnt++;
                        next[i*nynz + j*nz + 0] = s / cnt;
                    }
                }

                /* Z‑high face (k=nz-1), i,j interior only */
                for (int i=1; i<nx-1; ++i) {
                    for (int j=1; j<ny-1; ++j) {
                        double s = cur[i*nynz + j*nz + (nz-1)];
                        int cnt = 1 + 4 + 1; // self + x + y + z- (local)
                        s += cur[(i-1)*nynz + j*nz + (nz-1)];
                        s += cur[(i+1)*nynz + j*nz + (nz-1)];
                        s += cur[i*nynz + (j-1)*nz + (nz-1)];
                        s += cur[i*nynz + (j+1)*nz + (nz-1)];
                        s += cur[i*nynz + j*nz + (nz-2)];
                        if (nbB != -1) { s += rB[(size_t)f*hZ + i*ny + j]; cnt++; }
                        next[i*nynz + j*nz + (nz-1)] = s / cnt;
                    }
                }
            }
        } else {
            /* Generic r>1 boundary stencil – same as original (macro) */
#define GW(f,o,j,k)  rW [(size_t)(f)*hX+(size_t)((o)-1)*nynz   +(size_t)(j)*nz+(k)]
#define GE(f,o,j,k)  rE [(size_t)(f)*hX+(size_t)((o)-1)*nynz   +(size_t)(j)*nz+(k)]
#define GN(f,o,i,k)  rN [(size_t)(f)*hY+(size_t)((o)-1)*nx*nz  +(size_t)(i)*nz+(k)]
#define GS(f,o,i,k)  rS [(size_t)(f)*hY+(size_t)((o)-1)*nx*nz  +(size_t)(i)*nz+(k)]
#define GF(f,o,i,j)  rFr[(size_t)(f)*hZ+(size_t)((o)-1)*nx*ny  +(size_t)(i)*ny+(j)]
#define GB(f,o,i,j)  rB [(size_t)(f)*hZ+(size_t)((o)-1)*nx*ny  +(size_t)(i)*ny+(j)]

#define BSTENCIL(_i,_j,_k) do {                               \
    int _b=(_i)*nynz+(_j)*nz+(_k);                            \
    double _s=cur[_b]; int _c=1;                               \
    for(int _o=1;_o<=r;++_o){                                  \
        if((_i)-_o>=0){_s+=cur[_b-_o*nynz];_c++;}             \
        else if(nbW!=-1){_s+=GW(f,_o,_j,_k);_c++;}           \
        if((_i)+_o<nx){_s+=cur[_b+_o*nynz];_c++;}             \
        else if(nbE!=-1){_s+=GE(f,_o,_j,_k);_c++;}           \
        if((_j)-_o>=0){_s+=cur[_b-_o*nz];_c++;}               \
        else if(nbN!=-1){_s+=GN(f,_o,_i,_k);_c++;}           \
        if((_j)+_o<ny){_s+=cur[_b+_o*nz];_c++;}               \
        else if(nbS!=-1){_s+=GS(f,_o,_i,_k);_c++;}           \
        if((_k)-_o>=0){_s+=cur[_b-_o];_c++;}                  \
        else if(nbF!=-1){_s+=GF(f,_o,_i,_j);_c++;}           \
        if((_k)+_o<nz){_s+=cur[_b+_o];_c++;}                  \
        else if(nbB!=-1){_s+=GB(f,_o,_i,_j);_c++;}           \
    }                                                           \
    next[_b]=_s/(double)_c;                                    \
} while(0)

            for (int f=0; f<F; ++f) {
                const double *cur = data + (size_t)f * N;
                double *next = new_data + (size_t)f * N;
                for (int i=0; i<r; ++i)
                    for (int j=0; j<ny; ++j)
                        for (int k=0; k<nz; ++k) BSTENCIL(i,j,k);
                for (int i=nx-r; i<nx; ++i)
                    for (int j=0; j<ny; ++j)
                        for (int k=0; k<nz; ++k) BSTENCIL(i,j,k);
                for (int i=r; i<nx-r; ++i)
                    for (int j=0; j<r; ++j)
                        for (int k=0; k<nz; ++k) BSTENCIL(i,j,k);
                for (int i=r; i<nx-r; ++i)
                    for (int j=ny-r; j<ny; ++j)
                        for (int k=0; k<nz; ++k) BSTENCIL(i,j,k);
                for (int i=r; i<nx-r; ++i)
                    for (int j=r; j<ny-r; ++j)
                        for (int k=0; k<r; ++k) BSTENCIL(i,j,k);
                for (int i=r; i<nx-r; ++i)
                    for (int j=r; j<ny-r; ++j)
                        for (int k=nz-r; k<nz; ++k) BSTENCIL(i,j,k);
            }
#undef BSTENCIL
#undef GW
#undef GE
#undef GN
#undef GS
#undef GF
#undef GB
        }


        /* --------- isovalue edge counting --------- */
        /* Counts number of edges where field crosses isovalue */
        for (int f=0; f<F; ++f) lcnt[f] = 0;

        for (int f=0; f<F; ++f) {
            const double * restrict arr = new_data + (size_t)f * N;
            long long c = 0;
            const double iso = isovalue;

            /* interior edges – unroll k-loop by 4 */
            for (int i=0; i<nx; ++i) {
                for (int j=0; j<ny; ++j) {
                    const double * restrict row = arr + (size_t)i*nynz + (size_t)j*nz;

                    /* +Z edges (stride 1) */
                    int k = 0;
                    for (; k+3 < nz-1; k += 4) {
                        c += EDGE_ISO(row[k],   row[k+1], iso);
                        c += EDGE_ISO(row[k+1], row[k+2], iso);
                        c += EDGE_ISO(row[k+2], row[k+3], iso);
                        c += EDGE_ISO(row[k+3], row[k+4], iso);
                    }
                    for (; k < nz-1; ++k)
                        c += EDGE_ISO(row[k], row[k+1], iso);

                    /* +Y edges (j→j+1) */
                    if (j < ny-1) {
                        const double * restrict rp = row + nz;
                        for (k=0; k<nz; ++k)
                            c += EDGE_ISO(row[k], rp[k], iso);
                    }

                    /* +X edges (i→i+1) */
                    if (i < nx-1) {
                        const double * restrict rx = row + nynz;
                        for (k=0; k<nz; ++k)
                            c += EDGE_ISO(row[k], rx[k], iso);
                    }
                }
            }

            /* process‑boundary edges (off=0 layer) */
            if (nbE != -1) {
                const double * restrict h  = rE + (size_t)f * hX;
                const double * restrict loc = arr + (size_t)(nx-1) * nynz;
                for (int j=0; j<ny; ++j) {
                    const double * restrict lr = loc + (size_t)j * nz;
                    const double * restrict hr = h   + (size_t)j * nz;
                    for (int k=0; k<nz; ++k)
                        c += EDGE_ISO(lr[k], hr[k], iso);
                }
            }
            if (nbW != -1) {
                const double * restrict h = rW + (size_t)f * hX;
                for (int j=0; j<ny; ++j) {
                    const double * restrict lr = arr + (size_t)j * nz;
                    const double * restrict hr = h   + (size_t)j * nz;
                    for (int k=0; k<nz; ++k)
                        c += EDGE_ISO(lr[k], hr[k], iso);
                }
            }
            if (nbS != -1) {
                const double * restrict h = rS + (size_t)f * hY;
                for (int i=0; i<nx; ++i) {
                    const double * restrict lr = arr + (size_t)i*nynz + (size_t)(ny-1)*nz;
                    const double * restrict hr = h   + (size_t)i * nz;
                    for (int k=0; k<nz; ++k)
                        c += EDGE_ISO(lr[k], hr[k], iso);
                }
            }
            if (nbN != -1) {
                const double * restrict h = rN + (size_t)f * hY;
                for (int i=0; i<nx; ++i) {
                    const double * restrict lr = arr + (size_t)i * nynz;
                    const double * restrict hr = h   + (size_t)i * nz;
                    for (int k=0; k<nz; ++k)
                        c += EDGE_ISO(lr[k], hr[k], iso);
                }
            }
            if (nbB != -1) {
                const double * restrict h = rB + (size_t)f * hZ;
                for (int i=0; i<nx; ++i)
                    for (int j=0; j<ny; ++j)
                        c += EDGE_ISO(arr[(size_t)i*nynz + (size_t)j*nz + (nz-1)],
                                      h[(size_t)i*ny + j], iso);
            }
            if (nbF != -1) {
                const double * restrict h = rFr + (size_t)f * hZ;
                for (int i=0; i<nx; ++i)
                    for (int j=0; j<ny; ++j)
                        c += EDGE_ISO(arr[(size_t)i*nynz + (size_t)j*nz],
                                      h[(size_t)i*ny + j], iso);
            }

            lcnt[f] = c;
        }


        MPI_Reduce(lcnt, gcnt, F, MPI_LONG_LONG, MPI_SUM, 0, MPI_COMM_WORLD);

        if (!rank) {
            for (int f=0; f<F; ++f) {
                printf("%lld", gcnt[f]);
                if (f+1 < F) putchar(' ');
            }
            putchar('\n');
        }

        /* swap buffers */
        double *tmp = data; data = new_data; new_data = tmp;
    }

    /* ---------------- timing ---------------- */
    double elapsed = MPI_Wtime() - t0, maxT = 0.0;

    MPI_Reduce(&elapsed, &maxT, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (!rank) printf("%.6f\n", maxT);

    /* ---------------- cleanup ---------------- */
    free(data); free(new_data);
    free(sE); free(rE); free(sW); free(rW);
    free(sS); free(rS); free(sN); free(rN);
    free(sB); free(rB); free(sFr); free(rFr);
    free(lcnt); free(gcnt);

    MPI_Finalize();
    return 0;
}