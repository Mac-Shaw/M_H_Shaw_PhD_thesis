from qutip import *
import numpy as np
import numba as nb

@nb.njit(fastmath=True)
def _squeezed_state_fock_fast(alpha, r, phi, fockdim):
    # Defined in eq 254 of Caves' notes
    # Could probably be optimised by getting rid of some of those for loops and making that fact a bit more efficient.
    array = np.zeros((fockdim)).astype(np.complex128)
    const = np.exp(-(np.abs(alpha)**2 + np.conj(alpha)**2 * np.exp(2j*phi) * np.tanh(r) + np.log(np.cosh(r)))/2.0)
    x = alpha + np.conj(alpha) * np.exp(2j*phi) * np.tanh(r)
    logabsx = 0 if np.abs(x) < 10**(-10) else np.log(np.abs(x))
    phasex = 0 if np.abs(x) < 10**(-10) else np.angle(x)
    y = - np.exp(2j*phi) * np.tanh(r) / 2.0
    logabsy = 0 if np.abs(y) < 10**(-10) else np.log(np.abs(y))
    phasey = 0 if np.abs(y) < 10**(-10) else np.angle(y)
    logfact = np.arange(0, fockdim).astype(np.float64)
    logfact[0] = 1.0
    logfact = np.log(logfact).astype(np.float64)
    logfact = np.cumsum(logfact)
    #max_log = np.log(np.finfo(np.float64).max)
    max_num = np.finfo(np.float64).max/10_000
    for n in range(fockdim):
        coeff = 0
        for j in range(int(n/2)+1):
            logfact_factor = logfact[n]/2 - logfact[j] - logfact[n-2*j]
            if (np.abs(x) < 10**(-10) and (n - 2*j != 0)) or (np.abs(y) < 10**(-10) and (j != 0)):
                to_add = 0
            else:
                logfact_factor += (n-2*j) * logabsx + j * logabsy
                to_add = np.exp(logfact_factor) * np.exp(1j*(n-2*j)*phasex + 1j*j*phasey)
            coeff += to_add
        array[n] = const*coeff
    '''
    fact = np.arange(0, fockdim).astype(np.float64)
    fact[0] = 1.0
    fact = np.cumprod(fact)
    for n in range(fockdim):
        coeff = 0
        for j in range(int(n/2)+1):
            coeff += np.sqrt(fact[n])/(fact[j]*fact[n-2*j]) * x**(n-2*j) * y**j
        array[n] = const*coeff
    '''
    for n in range(fockdim):
        if np.real(array[n]) < max_num:
            pass
        else:
            if np.imag(array[n]) < max_num:
                pass
            else:
                array[n] = 0 + 0j
    return array
    
@nb.njit(fastmath=True)
def _biased_gkp_codewords_fast(Sigma, a1, b1, lim, fockdim):
    # Returns approximate codewords with envelope operator deformed s.t. it has covariance matrix Sigma.
    # Standard approximate codewords are recovered by substituting Sigma = tanh(Delta**2 / 2) * [[1,0],[0,1]].
    # Codewords are returned unnormalized
    zero = np.zeros(fockdim, dtype=np.complex128)
    one = np.zeros(fockdim, dtype=np.complex128)

    det_Sigma = np.linalg.det(Sigma)
    Delta = np.sqrt(2.0 * np.arctanh(np.sqrt(det_Sigma)))
    unit_Sigma = Sigma/np.sqrt(det_Sigma)
    rsign = np.sign(unit_Sigma[1,1]-unit_Sigma[0,0])
    if np.abs(rsign) < 10**(-10):
        rsign = 1.0
    r = rsign * np.abs(np.log(np.linalg.eigvals(unit_Sigma)[0])/2.0)
    if np.abs(r) < 10**(-10):
        phi = 0.0
    else:
        to_arc_sin = unit_Sigma[0,1] / np.sinh(2*r)
        if to_arc_sin > 1.0:
            phi = - np.pi/4.0
        elif to_arc_sin < -1.0:
            phi = np.pi/4.0
        else:
            phi = -np.arcsin(to_arc_sin)/2.0

    anew = a1*np.exp(-1j*phi)
    anew = np.exp(r)*np.real(anew) + 1j*np.exp(-r)*np.imag(anew)
    anew = anew*np.exp(1j*phi)

    bnew = b1*np.exp(-1j*phi)
    bnew = np.exp(r)*np.real(bnew) + 1j*np.exp(-r)*np.imag(bnew)
    bnew = bnew*np.exp(1j*phi)

    for n1 in range(-lim-1, lim + 1):
        for n2 in range(-2 * lim, 2 * lim + 1):

            if n1 > -lim-1:
                alpha = (2 * n1) * a1 + n2 * b1
                alpha_new = (2 * n1) * anew + n2 * bnew
                psi = _squeezed_state_fock_fast(np.exp(-Delta**2)*alpha, r, phi, fockdim)
                fac = np.exp(-(1-np.exp(-2*Delta**2)) * np.abs(alpha_new) ** 2/2)
                
                phase = (-1) ** (n1 * n2)
                zero += fac * phase * psi
            
            alpha = (2 * n1 + 1) * a1 + n2 * b1
            alpha_new = (2 * n1 + 1) * anew + n2 * bnew
            psi = _squeezed_state_fock_fast(np.exp(-Delta**2)*alpha, r, phi, fockdim)
            fac = np.exp(-(1-np.exp(-2*Delta**2)) * np.abs(alpha_new) ** 2/2)
            
            phase = np.exp(1j*np.pi*n1*n2 - 1j*np.pi*n2/2)
            one += fac * phase * psi
                
    return zero, one

@nb.njit(fastmath=True)
def _biased_gkp_groundstates_fast(Delta, noise_asymmetry, lattice_asymmetry, dim):
    # Using Eq 17 from Minh's note, but taking the real part of A.
    # Only allows rectangular GKP codes (alpha = lattice_asymmetry * sqalpha, beta = sqbeta / lattice_asymmetry) with a diagonal covariance matrix
    #         (Sigma = diag([noise_asymmetry, 1/noise_asymmetry])). (because there is still some bug with taking non-diagonal Sigma)
    # Other than that it's the more or less the same as biased_gkp_codewords_fast5.
    Sigma = Delta**2/2*np.array([[noise_asymmetry, 0], [0, 1/noise_asymmetry]])
    alpha = lattice_asymmetry * np.sqrt(np.pi/2)
    beta = 1j*np.sqrt(np.pi/2) / lattice_asymmetry
    
    temp_dim = 3*dim
    a = np.diag(np.sqrt(np.arange(1,temp_dim)).astype(np.complex128), k=1)
    q = (a.transpose() + a) / np.sqrt(2)
    p = (1j*a.transpose() - 1j*a) / np.sqrt(2)
    alpha_quadrature = -1j*alpha*a.transpose() + 1j* np.conj(alpha) * a
    beta_quadrature = -1j*beta*a.transpose() + 1j* np.conj(beta) * a
    alpha_eigensystem = np.linalg.eigh(alpha_quadrature)
    #alpha_cos = alpha_eigensystem[1] @ np.diag(np.cos(alpha_eigensystem[0])).astype(np.complex128) @ np.linalg.inv(alpha_eigensystem[1])
    alpha_cos2 = alpha_eigensystem[1] @ np.diag(np.cos(2*alpha_eigensystem[0])).astype(np.complex128) @ np.linalg.inv(alpha_eigensystem[1])
    beta_eigensystem = np.linalg.eigh(beta_quadrature)
    beta_cos = beta_eigensystem[1] @ np.diag(np.cos(beta_eigensystem[0])).astype(np.complex128) @ np.linalg.inv(beta_eigensystem[1])
    #beta_cos2 = beta_eigensystem[1] @ np.diag(np.cos(2*beta_eigensystem[0])).astype(np.complex128) @ np.linalg.inv(beta_eigensystem[1])

    def sigma_to_A(sigma):# Thanks Minh
        denom = (4 - sigma[1][1] * sigma[0][0] + sigma[0][1]**2)**2
        A_qq = -16*np.pi*(sigma[1][1]*(sigma[0][0]-2) - sigma[0][1]**2) * (sigma[1][1]*(sigma[0][0]+2) - sigma[0][1]**2) / denom
        A_qp = 64*np.pi*(sigma[1][1]*sigma[0][1] + sigma[0][1]*sigma[0][0])/denom
        A_pp = -16*np.pi*(-(sigma[1][1]-2)*sigma[0][0] + sigma[0][1]**2)*(-(sigma[1][1]+2)*sigma[0][0] + sigma[0][1]**2)/denom
        A_matrix = np.array([[A_qq, A_qp],[A_qp, A_pp]])
        return A_matrix

    
    M_zero_inv = np.array([[np.imag(beta), -np.real(beta)],[-2*np.imag(alpha), 2*np.real(alpha)]])/np.sqrt(np.pi)
    A_zero = M_zero_inv.T @ sigma_to_A(M_zero_inv @ Sigma @ M_zero_inv.T) @ M_zero_inv
    ham_zero = (A_zero[0][0] * q@q + A_zero[0][1] * (q@p + p@q) + A_zero[1][1] * p@p)/2 - (alpha_cos2 + beta_cos)
    temp_zero = np.linalg.eigh(ham_zero)[1][:,0]

    avg_phot_num = np.dot(temp_zero*np.conj(temp_zero), np.arange(temp_dim).astype(np.complex128))
    Delta_eff = 1/np.sqrt(2*avg_phot_num + 1)

    alpha_Delta_quadrature = alpha * np.exp(-Delta_eff**2) * a.transpose() - np.conj(alpha) * np.exp(Delta_eff**2) * a
    alpha_Delta_eigensystem = np.linalg.eig(alpha_Delta_quadrature)
    zero_to_one = alpha_Delta_eigensystem[1] @ np.diag(np.cosh(alpha_Delta_eigensystem[0])) @ np.linalg.inv(alpha_Delta_eigensystem[1])
    
    temp_one = zero_to_one @ temp_zero
    temp_one *= 1/np.dot(np.conj(temp_one), temp_one)
    return temp_zero[:dim], temp_one[:dim]

@nb.njit(fastmath=True)
def orthonormalise_codewords(encoding_array):
    #Using orthogonalisation procedure similar to for cat states
    #codewords are returned normalised and orthogonal
    
    zero_tilde = encoding_array[0]/np.linalg.norm(encoding_array[0])
    one_tilde = encoding_array[1]/np.linalg.norm(encoding_array[1])
    phi = np.angle(np.vdot(zero_tilde, one_tilde))
    
    plus = zero_tilde + np.exp(-1j*phi)*one_tilde
    plus *= 1/np.linalg.norm(plus)
    minus = zero_tilde - np.exp(-1j*phi)*one_tilde
    minus *= 1/np.linalg.norm(minus)
    
    zero1 = (plus + minus)/np.sqrt(2)
    one1 = (plus - minus)/np.sqrt(2) * np.exp(1j*phi)
    
    return zero1, one1

def biased_gkp_codewords(d, Sigma, alpha, beta, smax = 10):
    # Returns approximate codewords with envelope operator deformed s.t. it has covariance matrix Sigma.
    # Standard approximate codewords are recovered by substituting Sigma = tanh(Delta**2 / 2) * [[1,0],[0,1]].
    encoding_matrix = orthonormalise_codewords(_biased_gkp_codewords_fast(Sigma,alpha,beta,smax,d));
    return Qobj(np.array([encoding_matrix[0], encoding_matrix[1]]).T)

def biased_gkp_groundstates(d, Delta, noise_asymmetry, lattice_asymmetry):
    encoding_matrix = orthonormalise_codewords(_biased_gkp_groundstates_fast(float(Delta), float(noise_asymmetry), float(lattice_asymmetry), int(d)));
    return Qobj(np.array([encoding_matrix[0], encoding_matrix[1]]).T)