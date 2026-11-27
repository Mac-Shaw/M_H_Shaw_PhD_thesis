import numpy as np
from qutip import *
import scipy.special as sp

# a lot of this code is relatively old but I seem to remember it working

def mac_fock_to_pos_expec(qobj, q, phi = 0.0):
    if qobj.type == 'ket':
        return np.absolute(mac_fock_to_pos(qobj, q, phi))**2
    elif qobj.type == 'oper':
        rho = qobj.data.toarray()
        if np.isscalar(q):
            qv = np.array([q])
        else:
            qv = np.asarray(q)
        return mac_fock_dm_to_pos_expec(rho, qv, phi)

def mac_fock_to_pos(psi, q, phi=0.0):
    """
    Convert Fock basis coefficients to position basis wavefunction psi(q)
    :param psi: Fock basis vector
    :param q: position (array or scalar)
    :param phi: quadrature angle. phi=0.0: x-quadrature, phi=pi/2: y-quadrature
    :return: complex array
    """
    if isinstance(psi, Qobj):
        psin = psi.data.toarray().flatten()
    else:
        psin = psi
    psin = np.asarray(psin)
    if np.isscalar(q):
        qv = np.array([q])
    else:
        qv = np.asarray(q)
    return mac_fock_to_posv(psin, qv, np.array([phi]))

def mac_fock_to_posv(psiv, qv, phi):
    psiq = np.zeros((len(qv))).astype(np.complex128)
    for n in range(len(psiv)):
        if psiv[n] != 0:
            exponent = np.log(2)*n/2 - sp.loggamma(n+1)/2 - 1j*phi*n
            psiq = psiq + psiv[n]*np.exp(exponent)*sp.hermite(n, monic=True)(qv)
    psiq = psiq*np.exp( - qv**2/2)/(np.pi)**(0.25)
    return np.nan_to_num(psiq, nan = 0, posinf = 0, neginf = 0)

def mac_fock_dm_to_pos_expec(rhov, qv, phi):
    rhoq = np.zeros((len(qv))).astype(np.complex128)
    nmax = rhov.shape[0]
    for n in range(nmax):
        for m in range(nmax):
            if rhov[m][n] != 0:
                exponent = np.log(2)*(m+n)/2 - sp.loggamma(n+1)/2 - sp.loggamma(m+1)/2 + 1j*phi*(m-n)
                rhoq = rhoq + rhov[m][n]*np.exp(exponent)*sp.hermite(n, monic=True)(qv)*sp.hermite(m, monic=True)(qv)
    rhoq = rhoq*np.exp(-qv**2)/np.sqrt(np.pi)
    return np.real(np.nan_to_num(rhoq, nan = 0, posinf = 0, neginf = 0)).astype(np.float64)

def fock_to_sub(psiv, k1i, k2i, alpha, smax):
    #this code assumes beta is purely imaginary so it is determined entirely by alpha
    #just for a single-mode GKP qubit (not qudit)
    if type(alpha) in [int, float, complex, np.float64, np.complex128]:
        alphav = np.sqrt(2)*np.array([np.real(alpha), np.imag(alpha)])
    elif type(alpha) in [list, np.ndarray]:
        alphav = alpha
    k1v = np.array(k1i).astype(np.float64)
    k2v = np.array(k2i).astype(np.complex128)
    psisubv = np.zeros((2, len(k1v), len(k2v))).astype(np.complex128)
    for m in range(len(k1v)):
        k1 = k1v[m]
        q = []
        for s in range(-2*smax-1, 2*smax+2):
            q.append(k1 + s*alphav[0])
        psiqv = mac_fock_to_pos(psiv, q, phi = 0.0)
        #print(psiqv)
        zero_val = np.zeros(len(k2v)).astype(np.complex128)
        one_val = np.exp(-1j*(-2*smax-1)*alphav[0]*(k2v+(-smax-0.5)*alphav[1])-1j*k1*k2v/2)*psiqv[0]
        i = 1
        for s in range(-smax, smax+1):
            #print(np.exp(2j*s*alpha[0]*(k2v+s*alpha[1])+1j*k1*k2v/2)*psiqv[i])
            zero_val += np.exp(-2j*s*alphav[0]*(k2v+s*alphav[1])-1j*k1*k2v/2)*psiqv[i]
            one_val += np.exp(-1j*(2*s+1)*alphav[0]*(k2v+(s+0.5)*alphav[1])-1j*k1*k2v/2)*psiqv[i+1]
            i += 2
        zero_val *= np.sqrt(alphav[0]/np.pi)
        one_val *= np.sqrt(alphav[0]/np.pi)
        psisubv[0, m, :] = zero_val
        psisubv[1, m, :] = one_val
    return psisubv

def fock_to_zak(psiv, k1i, k2i, zeta, smax):
    #Zak states defined as stabilised by T(zeta), T(beta), where beta_1 = 0 and beta_2 = 2*pi/zeta_1.
    #So when comparing to the subsystem decomposition, you usually want to just set zeta = 2*alpha.
    if type(zeta) in [int, float, complex, np.float64, np.complex128]:
        zetav = np.sqrt(2)*np.array([np.real(zeta), np.imag(zeta)])
    elif type(zeta) in [list, np.ndarray]:
        zetav = zeta
    k1v = np.array(k1i).astype(np.float64)
    k2v = np.array(k2i).astype(np.complex128)
    psizakv = np.zeros((len(k1v), len(k2v))).astype(np.complex128)
    for m in range(len(k1v)):
        k1 = k1v[m]
        q = [[] for _ in range(-smax, smax+1)]
        for s in range(-smax, smax+1):
            q[s] = k1 + s*zetav[0]
        psiqv = mac_fock_to_pos(psiv, q, phi = 0.0)
        val = np.zeros(len(k2v)).astype(np.complex128)
        for s in range(-smax, smax+1):
            val += np.exp(-1j*s*zetav[0]*(k2v+s*zetav[1]/2)-1j*k1*k2v/2)*psiqv[s]
        val *= np.sqrt(zetav[0]/(2*np.pi))
        psizakv[m, :] = val
    return psizakv

def zak_to_fock(nmax, psizak, k1i, k2i, zeta, smax):
    k1v = np.array(k1i).astype(np.float64)
    k2v = np.array(k2i).astype(np.float64)
    psizakv = np.array(psizak)
    if np.shape(psizakv) != (len(k1v), len(k2v)):
        raise ValueError("psizak must be an array of size (len(k1i), len(k2i))")
    fock_coeffs = [[] for _ in range(nmax)]
    for n in range(nmax):
        fock_in_zak_bra = np.conj(fock_to_zak(basis(n+1,n), k1v, k2v, zeta, smax))
        fock_coeffs[n] = [2*np.pi / (len(k1i) * len(k2i)) * np.einsum('ij,ij->', fock_in_zak_bra, psizakv)]
    return Qobj(fock_coeffs)

def is_in_zak_patch(alpha, k1, k2):
    '''alpha must be completely sensible.'''
    if type(alpha) in [int, float, complex, np.float64, np.complex128]:
        alphav = np.sqrt(2)*np.array([np.real(alpha), np.imag(alpha)])
    elif type(alpha) in [list, np.ndarray]:
        alphav = alpha
    if np.abs(k2) > np.pi/(2*alphav[0]):
        return False
    elif k2 < - alphav[1] - np.pi/(2*alphav[0]):
        if k1 < - alphav[0]/2 - (alphav[1]-np.pi/alphav[0])**2/(2*alphav[0]) - (alphav[1]/alphav[0] + np.pi/alphav[0]**2)*k2:
            return False
        elif k1 > alphav[0]/2 + alphav[1]**2/(2*alphav[0]) - alphav[1]*k2/alphav[0]:
            return False
        else:
            return True
    elif k2 < alphav[1]+np.pi/(2*alphav[0]):
        if k1 < -alphav[0]/2 - alphav[1]**2/(2*alphav[0]) - alphav[1]*k2/alphav[0]:
            return False
        elif k1 > alphav[0]/2 + alphav[1]**2/(2*alphav[0]) - alphav[1]*k2/alphav[0]:
            return False
        else:
            return True
    else:
        if k1 < -alphav[0]/2 - alphav[1]**2/(2*alphav[0]) - alphav[1]*k2/alphav[0]:
            return False
        elif k1 > alphav[0]/2 + (alphav[1]+np.pi/alphav[0])**2/(2*alphav[0]) - (alphav[1]/alphav[0] + np.pi/alphav[0]**2)*k2:
            return False
        else:
            return True

def decode_sub(state, k1, k2, alpha):
    '''a very quick and dirty decoder. alpha must be COMPLETELY sensible. It qualitatively does the trick.'''
    if state.shape[1] != len(k1):
        print('the length of k1 does not match the state!')
    if state.shape[2] != len(k2):
        print('the length of k2 does not match the state!')
    
    decoded = Qobj([[0,0],[0,0]])
    for i in range(len(k1)):
        for j in range(len(k2)):
            if is_in_zak_patch(alpha,k1[i],k2[j]):
                ket = Qobj(state[:,i,j])
                decoded += ket*ket.dag()
    return decoded.unit()