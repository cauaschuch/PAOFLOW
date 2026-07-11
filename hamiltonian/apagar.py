import sympy as sp

x,y,z = sp.symbols('x y z')

basis = [
    x,   # px
    y,   # py
    z    # pz
]

def Lx(f):
    return -sp.I*(y*sp.diff(f,z)-z*sp.diff(f,y))

def Ly(f):
    return -sp.I*(z*sp.diff(f,x)-x*sp.diff(f,z))

def Lz(f):
    return -sp.I*(x*sp.diff(f,y)-y*sp.diff(f,x))

fz3 = (2*z**3-3*x**2*z-3*y**2*z)/(2*sp.sqrt(15))

fxz2 = x*(4*z**2-x**2-y**2)/(2*sp.sqrt(10))

fyz2 = y*(4*z**2-x**2-y**2)/(2*sp.sqrt(10))

fzx2y2 = z*(x**2-y**2)/2

fxyz = x*y*z

fx3y2 = x*(x**2-3*y**2)/(2*sp.sqrt(6))

fy3x2 = y*(3*x**2-y**2)/(2*sp.sqrt(6))



def operator_matrix(op,basis):
    n=len(basis)
    M=sp.zeros(n)

    for j,f in enumerate(basis):

        g=sp.expand(op(f))

        coeffs=sp.symbols(f'c0:{n}')

        expr=sum(coeffs[i]*basis[i] for i in range(n))

        eq=sp.Poly(sp.expand(expr-g),x,y,z)

        sol=sp.solve(eq.coeffs(), coeffs)

        for i in range(n):
            M[i,j]=sp.simplify(sol[coeffs[i]])

    return sp.Matrix(M)


basis = [
    fz3,
    fxz2,
    fyz2,
    fzx2y2,
    fxyz,
    fx3y2,
    fy3x2
]

Lxmat = operator_matrix(Lx,basis)
Lymat = operator_matrix(Ly,basis)
Lzmat = operator_matrix(Lz,basis)

print(Lxmat,)
print(Lymat)


import numpy as np

Lx_np = np.array(Lxmat.evalf(), dtype=np.complex128)
Ly_np = np.array(Lymat.evalf(), dtype=np.complex128)
Lz_np = np.array(Lzmat.evalf(), dtype=np.complex128)

s6,s10=np.sqrt(6.0),np.sqrt(10)
Lx,Ly,Lz=np.zeros((7,7), dtype=complex),np.zeros((7, 7), dtype=complex),np.zeros((7, 7), dtype=complex)
Lz[1,2],Lz[2,1],Lz[3,4],Lz[4,3],Lz[5,6],Lz[6,5]= -1j,1j,-2j,2j,-3j,3j
Lx[0,2],Lx[2,0]=-s6*1j,+s6*1j
Lx[1,4],Lx[4,1],Lx[2,3],Lx[3,2]=-1j*s10/2,1j*s10/2,1j*s10/2,-1j*s10/2
Lx[3,5],Lx[5,3],Lx[4,6],Lx[6,4]=s6/2,s6/2,s6/2,s6/2
Ly[0,1],Ly[1,0]=s6*1j,-s6*1j
Ly[1,3],Ly[3,1],Ly[2,4],Ly[4,2]=1j*s10/2,-1j*s10/2,1j*s10/2,-1j*s10/2
Ly[3,6],Ly[6,3],Ly[4,5],Ly[5,4]=s6/2,s6/2,-s6/2,-s6/2
print(Lx_np)
print(Ly_np)
print(Lz_np)

comm = Lx_np @ Ly_np - Ly_np @ Lx_np
print(np.max(np.abs(comm - 1j*Lz_np)))