import numpy as np
s6,s10=np.sqrt(6.0),np.sqrt(10)
Lx,Ly,Lz=np.zeros((7,7), dtype=complex),np.zeros((7, 7), dtype=complex),np.zeros((7, 7), dtype=complex)
Lz[1,2],Lz[2,1],Lz[3,4],Lz[4,3],Lz[5,6],Lz[6,5]= -1j,1j,-2j,2j,-3j,3j
Lx[0,2],Lx[2,0]=-s6*1j,+s6*1j
Lx[1,4],Lx[4,1],Lx[2,3],Lx[3,2]=-1j*s10/2,1j*s10/2,1j*s10/2,-1j*s10/2
Lx[3,5],Lx[5,3],Lx[4,6],Lx[6,4]=s6/2,s6/2,s6/2,s6/2
Ly[0,1],Ly[1,0]=s6*1j,-s6*1j
Ly[1,3],Ly[3,1],Ly[2,4],Ly[4,2]=1j*s10/2,-1j*s10/2,1j*s10/2,-1j*s10/2
Ly[3,6],Ly[6,3],Ly[4,5],Ly[5,4]=s6/2,s6/2,-s6/2,-s6/2
    
print(Lz)
comm = Lx @ Ly - Ly @ Lx
#print(np.max(np.abs(comm - 1j*Lz)))
#
#evals, evecs = np.linalg.eigh(Lz)
#print(evals)
#print(evecs)
#
#sx = 0.5*np.array([[0,1],[1,0]])
#sy = 0.5*np.array([[0,-1j],[1j,0]])
#sz = 0.5*np.array([[1,0],[0,-1]])
#
#HSOC = (
#    np.kron(Lx,sx)
#  + np.kron(Ly,sy)
#  + np.kron(Lz,sz)
#)
#
#evals = np.linalg.eigvalsh(HSOC)
#print(np.round(evals,10))