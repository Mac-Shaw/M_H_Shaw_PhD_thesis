import numba as nb
import os
from qutip import *
import numpy as np
import scipy.special as sp
import scipy.integrate as integrate
import itertools
from timeit import default_timer as timer


def SdB_to_Delta(SdB):
    return 10**(-SdB/20)
def Delta_to_SdB(Delta):
    return -20*np.log10(Delta)

def transf(p, fig, ax):
    p1 = ax.transData.transform(p)
    p2 = fig.transFigure.inverted().transform(p1)
    return (p2[0]* 3.40457, p2[1] * 2)
def display_rotn(d0, d1, fig, ax):
    p0 = transf(d0, fig, ax)
    p1 = transf(d1, fig, ax)
    dy = (p1[1] - p0[1])
    dx = (p1[0] - p0[0])
    return np.degrees(np.arctan2(dy, dx))

def error_est(Delta, z):
    '''
    Gives the error estimate 1-<+|M_z|+> for a measurement with bin size z.
    '''
    return 4*Delta/(z*np.sqrt(np.pi)) * np.exp(-z**2/(4*Delta**2))

@nb.njit(fastmath=True)
def _coherent_fock_fast(alpha, fockdim):
    # adapted from qutip
    sqrtn = np.sqrt(np.arange(0, fockdim))
    sqrtn[0] = 1  # Get rid of divide by zero warning
    data = alpha / sqrtn
    data[0] = np.exp(-abs(alpha) ** 2 / 2.0)
    data = np.cumprod(data)  # Reuse sqrtn array
    return data

def _gkp_codewords_fast(Delta, a1, b1, lim, fockdim):
    # Using Eqn (C5) in PRX 10, 011058 (2020)
    # The formula for |1> comes from applying T(alpha)|0>, this way the phase is guaranteed to be correct.
    # codewords are returned unnormalized
    zero = np.zeros(fockdim, dtype=np.complex128)
    one = np.zeros(fockdim, dtype=np.complex128)
    
    for n1 in range(-lim - 1, lim + 1):
        for n2 in range(-2 * lim, 2 * lim + 1):

            if n1 > - lim - 1:
                alpha = (2 * n1) * a1 + n2 * b1
                psi = _coherent_fock_fast(np.exp(-Delta**2)*alpha, fockdim)
                fac = np.exp(-(1-np.exp(-2*Delta**2)) * np.abs(alpha) ** 2/2)
                
                phase = (-1) ** (n1 * n2)
                zero += fac * phase * psi

            alpha = (2 * n1 + 1) * a1 + n2 * b1
            psi = _coherent_fock_fast(np.exp(-Delta**2)*alpha, fockdim)
            fac = np.exp(-(1-np.exp(-2*Delta**2)) * np.abs(alpha) ** 2/2)
            
            phase = np.exp(1j*np.pi*n1*n2 - 1j*np.pi*n2/2)
            one += fac * phase * psi
                
    return zero, one

def orthonormal_gkp_codewords(Delta, a1, b1, lim, fockdim):
    #Using orthogonalisation procedure similar to for cat states
    #codewords are returned normalised and orthogonal
    gkp_array = _gkp_codewords_fast(Delta, a1, b1, lim, fockdim)
    
    zero_tilde = gkp_array[0]/np.linalg.norm(gkp_array[0])
    one_tilde = gkp_array[1]/np.linalg.norm(gkp_array[1])
    phi = np.angle(np.vdot(zero_tilde, one_tilde))
    
    plus = zero_tilde + np.exp(-1j*phi)*one_tilde
    plus *= 1/np.linalg.norm(plus)
    minus = zero_tilde - np.exp(-1j*phi)*one_tilde
    minus *= 1/np.linalg.norm(minus)
    
    zero1 = (plus + minus)/np.sqrt(2)
    one1 = (plus - minus)/np.sqrt(2) * np.exp(1j*phi)
    
    return zero1, one1

def pauli_power(pauli, power):
    if type(power) not in [int, np.int16, np.int32, np.int64]:
        raise ValueError('power should be an integer')
    if power % 2 == 0:
        return qeye(2)
    else:
        return pauli
        
def vec_to_pauli(vec):
    if len(vec) % 2 == 1:
        raise ValueError('vec should have an even number of entries')
    n = int(len(vec)/2)
    pauli = np.exp(1j*np.pi*vec[0]*vec[n]/2) * pauli_power(sigmax(), vec[0]) * pauli_power(sigmaz(), vec[n])
    for i in range(1, n):
        to_tensor = np.exp(1j*np.pi*vec[i]*vec[n+i]/2) * pauli_power(sigmax(), vec[i]) * pauli_power(sigmaz(), vec[n+i])
        pauli = tensor(pauli, to_tensor)
    return pauli

def phot_no(d, alpha, beta, Delta_range, orthogonalised = True):
    phot = np.zeros([len(Delta_range)])
    for i in range(len(Delta_range)):
        if orthogonalised:
            gkp_array = orthonormal_gkp_codewords(Delta_range[i], alpha, beta, 10, d)
        else:
            gkp_array_unnorm = _gkp_codewords_fast(Delta_range[i], alpha, beta, 10, d)
            gkp_array = [gkp_array_unnorm[0], gkp_array_unnorm[1]]
        S = Qobj(gkp_array).trans()
        phot[i] = np.real((S.dag()*num(d)*S).tr()/(S.dag()*S).tr())
    return phot
def Delta_est(d, alpha, beta, Delta_range, orthogonalised = True):
    Delta_X = np.zeros([len(Delta_range)])
    Delta_Z = np.zeros([len(Delta_range)])
    SX = displace(d, 2*alpha)
    SZ = displace(d, 2*beta)
    for i in range(len(Delta_range)):
        if orthogonalised:
            gkp_array = orthonormal_gkp_codewords(Delta_range[i], alpha, beta, 10, d)
        else:
            gkp_array = _gkp_codewords_fast(Delta_range[i], alpha, beta, 10, d)
        S = Qobj(gkp_array).trans()
        SX_expec = (S.dag()*SX*S).tr()/((S.dag()*S).tr())
        SZ_expec = (S.dag()*SZ*S).tr()/((S.dag()*S).tr())
        Delta_X[i] = np.sqrt(-np.log(np.absolute(SX_expec)**2))/(2*np.absolute(alpha))
        Delta_Z[i] = np.sqrt(-np.log(np.absolute(SZ_expec)**2))/(2*np.absolute(beta))
    return Delta_X, Delta_Z
def squeezing_est(d, alpha, beta, Delta_range, orthogonalised = True):
    Delta_X, Delta_Z = Delta_est(d, alpha, beta, Delta_range, orthogonalised)
    Delta_ave = (Delta_X + Delta_Z)/2
    squeeze = Delta_to_SdB(Delta_ave)
    return squeeze
def squeeze_to_phot(squeeze_array, phot_array, new_tick_vals):
    xticks = []
    i=0
    j=0
    while i < len(squeeze_array) and j < len(new_tick_vals):
        if squeeze_array[i] >= new_tick_vals[j]:
            y1 = squeeze_array[i-1]
            y2 = squeeze_array[i]
            x = phot_array[i-1] + (phot_array[i]-phot_array[i-1])*(new_tick_vals[j] - y1)/(y2 - y1)
            xticks.append(x)
            if j < len(new_tick_vals) - 1:
                if squeeze_array[i] < new_tick_vals[j+1]:
                    i += 1
            j += 1
        else:
            i += 1
    return np.array(xticks)

def orthonormalisation_op(n, superop):
    '''
    Given a CP (but not necessarily TP) superoperator super = tr_S(J[U e^(-Delta^2 a^dag a) E] rho), where:
        E encodes rho into an ideal GKP codestate,
        e^(-Delta^2 a^dag a) is the envelope operator,
        U is a unitary operator,
        J[O] rho = O rho O^dag, and
        tr_S indicates the partial trace over the stabiliser subsystem;
    then orthonormalise_super returns a map C, where C orthonormalises the GKP codewords according
    to my orthonormalisation procedure (see GKP_codewords.py, and my LaTeX note orthogonalisation.pdf).
    n is the number of qubits upon which superop acts upon.
    '''
    basis_elements = [[basis(2,i)*basis(2,j).dag() for j in range(2)] for i in range(2)]
    if n == 1:
        ips = [[superop(basis(2,j)*basis(2,i).dag()).tr() for j in range(2)] for i in range(2)]
    else:
        ips = [[0,0],[0,0]]
        for i,j in itertools.product(range(2), range(2)):
            operator = basis(2,j) * basis(2,i).dag()
            operator_tensor = operator
            for k in range(1,n):
                operator_tensor = tensor(operator, operator_tensor)
            ips[i][j] = (superop(operator_tensor).tr())**(1/n)
    phi = np.angle(ips[0][1])
    R = np.abs(ips[0][1])/np.sqrt(ips[0][0]*ips[1][1])
    M = Qobj([[(1/np.sqrt(1+R) + 1/np.sqrt(1-R))/(2*np.sqrt(ips[0][0])),
              np.exp(1j*phi)*(1/np.sqrt(1+R) - 1/np.sqrt(1-R))/(2*np.sqrt(ips[0][0]))],
              [np.exp(-1j*phi)*(1/np.sqrt(1+R) - 1/np.sqrt(1-R))/(2*np.sqrt(ips[1][1])),
              (1/np.sqrt(1+R) + 1/np.sqrt(1-R))/(2*np.sqrt(ips[1][1]))]])
    M_tensored = M
    for i in range(1,n):
        M_tensored = tensor(M, M_tensored)
    return M_tensored

def orthonormalise_super(n, superop):
    '''
    Given a CP (but not necessarily TP) superoperator super = tr_S(J[U e^(-Delta^2 a^dag a) E] rho), where:
        E encodes rho into an ideal GKP codestate,
        e^(-Delta^2 a^dag a) is the envelope operator,
        U is a unitary operator,
        J[O] rho = O rho O^dag, and
        tr_S indicates the partial trace over the stabiliser subsystem;
    then orthonormalise_super returns a CPTP map super * J[C], where C orthonormalises the GKP codewords according
    to my orthonormalisation procedure (see GKP_codewords.py, and my LaTeX note orthogonalisation.pdf).
    n is the number of qubits upon which superop acts upon.
    '''
    M_tensored = orthonormalisation_op(n, superop)
    superop_orth = superop * sprepost(M_tensored, M_tensored.dag())
    return superop_orth

def entanglement_fidelity(n, superop, d=2):
    '''
    Calculates the entanglement fidelity of a quantum channel F_e(E) = <MM| (I otimes E)(|MM X MM|) |MM>, where
        |MM> is the maximally entangled state between two qudit Hilbert spaces.
    d is be the dimension of each qudit, n is the number of qudits.
    '''
    n_zero = Qobj(np.zeros(d))
    n_id = qeye(d)
    for j in range(1,n):
        n_zero = tensor(Qobj(np.zeros(d)),n_zero)
        n_id = tensor(qeye(d), n_id)
    MM = tensor(n_zero, n_zero)
    
    
    for i in range(d**n):
        to_add = basis(d,i % d)
        for j in range(1,n):
            tensor_index = np.int64(np.floor( i/(d**j) )) % d**j
            to_add = tensor(basis(d,tensor_index), to_add)
        MM += tensor(to_add, to_add)
    MM = MM.unit()
    out = super_tensor(to_super(n_id),superop)(MM)
    return MM.overlap(out.unit())

def mac_average_gate_fidelity(n, superop, gate, d=2):
    '''
    Calculates the average gate fidelity of a quantum channel E using Eq (3) of Nielsen's 2002 paper.
    '''
    ent_fid = entanglement_fidelity(n, to_super(gate.dag()) * superop, d)
    return ((d**n)*ent_fid + 1)/(d**n + 1)
    
def num_partial_trace(f, smax, pm_sym = False, equiv_syms = [np.array([[1, 0], [0, 1]])], conj_syms = []):
    '''
    Calculates the partial trace over the stabiliser subsystem of O|bar{psi}>, where O is an operator with
        characteristic function f(x,y) = Tr(O T^dag ([x, y]))/2pi
    Returns a superoperator which acts on the initial ideal GKP encoded logical information and returns the 
        density operator in the logical subsystem after the partial trace.
    Set pm_symmetry = True if f(x,y) = f(-x, -y). (If this is the case then you should also add -I to equiv_syms)
    equiv_syms is a list of matrices M such that: M^T Omega M = Omega, M D_sq = D_sq, and f(Mv) = f(v).
    conj_syms is a list of matrices M such that: M^T Omega M = -Omega, M D_sq = D_sq, and f(Mv) = f*(v).
        In the above, Omega = [[0,1],[-1,0]] is the standard symplectic matrix in R^2.
    The code the symmetries pm_symmetry, equiv_syms and conj_syms to reduce the number of numerical integrals it calculates.
    '''
    superop = to_super(Qobj(np.zeros((2,2)).astype(np.complex128)))
    total_error = 0
    vectors_list = []
    integral_list = []
    error_list = []
    for s1 in range(-smax, smax+1):
        for s2 in range(-smax, smax+1):
            for spr1 in range(-smax, smax+1):
                for spr2 in range(-smax, smax+1):
                    prefactor = 0
                    s_vec = np.array([s1, s2])
                    spr_vec = np.array([spr1, spr2])
                    
                    for M in equiv_syms:
                        equiv_s_vec = M @ s_vec
                        equiv_spr_vec = M @ spr_vec
                        equiv_tuple = tuple([equiv_s_vec[0], equiv_s_vec[1], 
                                            equiv_spr_vec[0], equiv_spr_vec[1]])
                        if equiv_tuple in vectors_list:
                            equiv_index = vectors_list.index(equiv_tuple)
                            prefactor = integral_list[equiv_index]
                            error = error_list[equiv_index]
                            break
                        elif pm_sym:
                            equiv_swap_tuple = tuple([equiv_spr_vec[0], equiv_spr_vec[1],
                                                     equiv_s_vec[0], equiv_s_vec[1]])
                            if equiv_swap_tuple in vectors_list:
                                equiv_swap_index = vectors_list.index(equiv_swap_tuple)
                                prefactor = np.conj(integral_list[equiv_swap_index])
                                error = error_list[equiv_swap_index]
                                break
                                
                    else:
                        for M in conj_syms:
                            conj_s_vec = M @ s_vec
                            conj_spr_vec = M @ spr_vec
                            conj_tuple = tuple([conj_s_vec[0], conj_s_vec[1], 
                                                conj_spr_vec[0], conj_spr_vec[1]])
                            if conj_tuple in vectors_list:
                                conj_index = vectors_list.index(conj_tuple)
                                prefactor = np.conj(integral_list[conj_index])
                                error = error_list[conj_index]
                                break
                            elif pm_sym:
                                conj_swap_tuple = tuple([conj_spr_vec[0], conj_spr_vec[1],
                                                       conj_s_vec[0], conj_s_vec[1]])
                                if conj_swap_tuple in vectors_list:
                                    conj_swap_index = vectors_list.index(conj_swap_tuple)
                                    prefactor = integral_list[conj_swap_index]
                                    error = error_list[conj_swap_index]
                                    break
                        else:
                            def integrand(x, y):
                                t1 = f(x + s1*np.sqrt(np.pi), y + s2*np.sqrt(np.pi))
                                t2 = np.conj(f(-x - spr1*np.sqrt(np.pi), -y - spr2*np.sqrt(np.pi)))
                                t3 = np.exp(1j*np.sqrt(np.pi)*(x*(s2-spr2) - y*(s1-spr1))/2)
                                return t1*t2*t3
                            real_prefactor, real_error = integrate.dblquad(lambda x,y: np.real(integrand(x,y)),
                                                                           -np.sqrt(np.pi)/2, np.sqrt(np.pi)/2,
                                                                              -np.sqrt(np.pi)/2, np.sqrt(np.pi)/2)
                            imag_prefactor, imag_error = integrate.dblquad(lambda x,y: np.imag(integrand(x,y)),
                                                                           -np.sqrt(np.pi)/2, np.sqrt(np.pi)/2,
                                                                              -np.sqrt(np.pi)/2, np.sqrt(np.pi)/2)
                            prefactor = real_prefactor + 1j*imag_prefactor
                            error = real_error + imag_error
                            
                            vectors_list.append(tuple([s1, s2, spr1, spr2]))
                            integral_list.append(prefactor)
                            error_list.append(error)
                            
                    superop_to_add = sprepost(pauli_power(sigmax(),s1) * pauli_power(sigmaz(),s2),pauli_power(sigmaz(),spr2) * pauli_power(sigmax(),spr1))
                    superop += prefactor * np.exp(1j*np.pi*(s1*s2-spr1*spr2)/2) * superop_to_add
                    total_error += error
    return superop, total_error

def id_superop(Delta, smax = 1):
    '''
    Returns the superoperator corresponding to tr_S (e^(-Delta^2 a^dag a) |psi> . hc)
    '''
    
    I = np.array([[1,0],[0,1]])
    A = np.array([[1,0],[0,-1]])
    B = np.array([[0,-1],[1,0]])
    C = np.array([[0,1],[1,0]])

    D4_plus = [I, -I, B, -B]
    D4_minus = [A, -A, C, -C]
    
    def id_approx(x, y):
        return np.exp(-(x**2 + (y)**2)/(4*np.tanh((Delta**2)/2)))
    
    return num_partial_trace(id_approx, smax, pm_sym = True, equiv_syms = D4_plus, conj_syms = D4_minus)[0]

def phase_superop(Delta, n = 1, smax = 1):
    '''
    Returns the superoperator corresponding to tr_S (\bar{S}^n e^(-Delta^2 a^dag a) |psi> . hc)
    '''
    I = np.array([[1,0],[0,1]])
    S_gate = Qobj([[1,0],[0,1j]])
    
    def id_approx(x, y):
        return np.exp(-(x**2 + (y-n*x)**2)/(4*np.tanh((Delta**2)/2)))
    
    return num_partial_trace(id_approx, smax, pm_sym = True, equiv_syms = [I, -I])[0] * sprepost(S_gate**n, S_gate.dag()**n)

def int_hex_patch(Delta, s1, s2, spr1, spr2):
    hexalpha = np.exp(-np.pi*1j/6)*np.sqrt(np.pi/np.sqrt(3))
    hexbeta = 1j*np.sqrt(np.pi/np.sqrt(3))
    alpha = np.sqrt(2)*np.array([np.real(hexalpha), np.imag(hexalpha)])
    beta = np.sqrt(2)*np.array([np.real(hexbeta), np.imag(hexbeta)])    
    
    t = s1*alpha + s2*beta
    tpr = spr1*alpha + spr2*beta
    def real_f(v1, v2):
        exponent = - (v1+t[0])**2 - (v2+t[1])**2 - (v1+tpr[0])**2 - (v2+tpr[1])**2
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v1*(t[1]-tpr[1]) - v2*(t[0]-tpr[0])
        return np.exp(exponent) * np.cos(symp/2)
    
    def imag_f(v1, v2):
        exponent = - (v1+t[0])**2 - (v2+t[1])**2 - (v1+tpr[0])**2 - (v2+tpr[1])**2
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v1*(t[1]-tpr[1]) - v2*(t[0]-tpr[0])
        return np.exp(exponent) * np.sin(symp/2)
    v2_lim = np.sqrt(np.pi/(2*np.sqrt(3)))
    v1_lim = lambda y: -np.abs(y)/np.sqrt(3) + np.sqrt(2*np.pi/(3*np.sqrt(3)))
    
    real_int, real_error = integrate.dblquad(real_f, -v2_lim, v2_lim, lambda y: -v1_lim(y), v1_lim)
    imag_int, imag_error = integrate.dblquad(imag_f, -v2_lim, v2_lim, lambda y: -v1_lim(y), v1_lim)
    
    return real_int + 1j*imag_int, real_error + imag_error

def id_hex_superop(Delta, smax = 1):
    superop = to_super(Qobj(np.zeros((2,2)).astype(np.complex128)))
    total_error = 0
    M = np.array([[np.sqrt(np.sqrt(3)/2), 0], [-1/np.sqrt(2*np.sqrt(3)), np.sqrt(2/np.sqrt(3))]])
    
    D6_plus = []
    D6_minus = []

    r1 = np.array([[1,-1],[1,0]])
    s0 = np.array([[1,0],[1,-1]])

    for k in range(6):
        rk = np.linalg.matrix_power(r1, k)
        D6_plus.append(rk)
        D6_minus.append(rk @ s0)
        
    '''s_full_list = [(0,0,0,0)]
    small_s_vecs = []
    for i in range(6):
        small_s_vecs.append((np.linalg.matrix_power(r1,i)@np.array([[1],[0]])).T[0])

    for i in range(6):
        for j in range(2):
            vec = []
            for k in range(2):
                if k == j:
                    vec.append(small_s_vecs[i][0])
                    vec.append(small_s_vecs[i][1])
                else:
                    vec.append(0)
                    vec.append(0)
            s_full_list.append((vec[0], vec[1], vec[2], vec[3]))
    print(s_full_list)'''
    
    s_range = range(-smax, smax+1)
    s_done = []
    for s1, s2, spr1, spr2 in itertools.product(s_range,s_range,s_range,s_range):
        s_vec_full = (s1, s2, spr1, spr2)
        if s_vec_full in s_done:
            continue
        else:
            factor, error = int_hex_patch(Delta, s1, s2, spr1, spr2)
            total_error = max(total_error, error)
            
            for T in D6_plus:
                s_vec_i = T @ np.array([[s1], [s2]])
                spr_vec_i = T @ np.array([[spr1], [spr2]])
                s_vec = [s_vec_i[0][0], s_vec_i[1][0]]
                spr_vec = [spr_vec_i[0][0], spr_vec_i[1][0]]
                
                s_vec_full = (s_vec[0], s_vec[1], spr_vec[0], spr_vec[1])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += factor * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                
                s_swap_vec_full = (spr_vec[0], spr_vec[1], s_vec[0], s_vec[1])
                
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
            
            for T in D6_minus:
                s_vec_i = T @ np.array([[s1], [s2]])
                spr_vec_i = T @ np.array([[spr1], [spr2]])
                s_vec = [s_vec_i[0][0], s_vec_i[1][0]]
                spr_vec = [spr_vec_i[0][0], spr_vec_i[1][0]]
                
                s_vec_full = (s_vec[0], s_vec[1], spr_vec[0], spr_vec[1])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                    
                s_swap_vec_full = (spr_vec[0], spr_vec[1], s_vec[0], s_vec[1])
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += factor * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
                    
    return superop, error

def int_hex_phase_patch(Delta, s1, s2, spr1, spr2):
    hexalpha = np.exp(-np.pi*1j/6)*np.sqrt(np.pi/np.sqrt(3))
    hexbeta = 1j*np.sqrt(np.pi/np.sqrt(3))
    alpha = np.sqrt(2)*np.array([[np.real(hexalpha)], [np.imag(hexalpha)]])
    beta = np.sqrt(2)*np.array([[np.real(hexbeta)], [np.imag(hexbeta)]])   
    MS = np.array([[1,0],[2/np.sqrt(3),1]])
    MSinv = np.array([[1,0],[-2/np.sqrt(3),1]])
    MS_metric = MSinv.T @ MSinv
    
    t = MS @ (s1*alpha + s2*beta)
    tpr = MS @ (spr1*alpha + spr2*beta)
    def real_f(v1, v2):
        u = np.array([[v1],[v2]]) + t
        upr = np.array([[v1],[v2]]) + tpr
        exponent = (- u.T @ MS_metric @ u - upr.T @ MS_metric @ upr)[0,0]
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v1*(t[1,0]-tpr[1,0]) - v2*(t[0,0]-tpr[0,0])
        return np.exp(exponent) * np.cos(symp/2)
    
    def imag_f(v1, v2):
        u = np.array([[v1],[v2]]) + t
        upr = np.array([[v1],[v2]]) + tpr
        exponent = (- u.T @ MS_metric @ u - upr.T @ MS_metric @ upr)[0,0]
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v1*(t[1,0]-tpr[1,0]) - v2*(t[0,0]-tpr[0,0])
        return np.exp(exponent) * np.sin(symp/2)
    v2_lim = np.sqrt(np.pi/(2*np.sqrt(3)))
    v1_lim = lambda y: -np.abs(y)/np.sqrt(3) + np.sqrt(2*np.pi/(3*np.sqrt(3)))
    
    real_int, real_error = integrate.dblquad(real_f, -v2_lim, v2_lim, lambda y: -v1_lim(y), v1_lim)
    imag_int, imag_error = integrate.dblquad(imag_f, -v2_lim, v2_lim, lambda y: -v1_lim(y), v1_lim)
    
    return real_int + 1j*imag_int, real_error + imag_error

def phase_hex_superop(Delta, smax = 1):
    superop = to_super(Qobj(np.zeros((2,2)).astype(np.complex128)))
    total_error = 0
    M = np.array([[np.sqrt(np.sqrt(3)/2), 0], [-1/np.sqrt(2*np.sqrt(3)), np.sqrt(2/np.sqrt(3))]])
    S_gate = Qobj([[1,0],[0,1j]])
    
    S_plus = [np.array([[1,0],[0,1]]), np.array([[-1,0],[0,-1]])]
    S_minus = [np.array([[0,1],[1,0]]), np.array([[0,-1],[-1,0]])]

    s_range = range(-smax, smax+1)
    s_done = []
    for s1, s2, spr1, spr2 in itertools.product(s_range,s_range,s_range,s_range):
        s_vec_full = (s1, s2, spr1, spr2)
        if s_vec_full in s_done:
            continue
        else:
            factor, error = int_hex_phase_patch(Delta, s1, s2, spr1, spr2)
            total_error = max(total_error, error)
            
            for T in S_plus:
                s_vec_i = T @ np.array([[s1], [s2]])
                spr_vec_i = T @ np.array([[spr1], [spr2]])
                s_vec = [s_vec_i[0][0], s_vec_i[1][0]]
                spr_vec = [spr_vec_i[0][0], spr_vec_i[1][0]]
                
                s_vec_full = (s_vec[0], s_vec[1], spr_vec[0], spr_vec[1])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += factor * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                
                s_swap_vec_full = (spr_vec[0], spr_vec[1], s_vec[0], s_vec[1])
                
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
            
            for T in S_minus:
                s_vec_i = T @ np.array([[s1], [s2]])
                spr_vec_i = T @ np.array([[spr1], [spr2]])
                s_vec = [s_vec_i[0][0], s_vec_i[1][0]]
                spr_vec = [spr_vec_i[0][0], spr_vec_i[1][0]]
                
                s_vec_full = (s_vec[0], s_vec[1], spr_vec[0], spr_vec[1])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                    
                s_swap_vec_full = (spr_vec[0], spr_vec[1], s_vec[0], s_vec[1])
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += factor * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
                    
    return sprepost(S_gate, S_gate.dag()) * superop, error

def int_hex_phase_n_patch(Delta, s1, s2, spr1, spr2, n = 2):
    hexalpha = np.exp(-np.pi*1j/6)*np.sqrt(np.pi/np.sqrt(3))
    hexbeta = 1j*np.sqrt(np.pi/np.sqrt(3))
    alpha = np.sqrt(2)*np.array([[np.real(hexalpha)], [np.imag(hexalpha)]])
    beta = np.sqrt(2)*np.array([[np.real(hexbeta)], [np.imag(hexbeta)]])   
    MS = np.array([[1,0],[2*n/np.sqrt(3),1]])
    MSinv = np.array([[1,0],[-2*n/np.sqrt(3),1]])
    MS_metric = MSinv.T @ MSinv
    
    t = MS @ (s1*alpha + s2*beta)
    tpr = MS @ (spr1*alpha + spr2*beta)
    def real_f(v1, v2):
        u = np.array([[v1],[v2]]) + t
        upr = np.array([[v1],[v2]]) + tpr
        exponent = (- u.T @ MS_metric @ u - upr.T @ MS_metric @ upr)[0,0]
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v1*(t[1,0]-tpr[1,0]) - v2*(t[0,0]-tpr[0,0])
        return np.exp(exponent) * np.cos(symp/2)
    
    def imag_f(v1, v2):
        u = np.array([[v1],[v2]]) + t
        upr = np.array([[v1],[v2]]) + tpr
        exponent = (- u.T @ MS_metric @ u - upr.T @ MS_metric @ upr)[0,0]
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v1*(t[1,0]-tpr[1,0]) - v2*(t[0,0]-tpr[0,0])
        return np.exp(exponent) * np.sin(symp/2)
    v2_lim = np.sqrt(np.pi/(2*np.sqrt(3)))
    v1_lim = lambda y: -np.abs(y)/np.sqrt(3) + np.sqrt(2*np.pi/(3*np.sqrt(3)))
    
    real_int, real_error = integrate.dblquad(real_f, -v2_lim, v2_lim, lambda y: -v1_lim(y), v1_lim)
    imag_int, imag_error = integrate.dblquad(imag_f, -v2_lim, v2_lim, lambda y: -v1_lim(y), v1_lim)
    
    return real_int + 1j*imag_int, real_error + imag_error

def phase_n_hex_superop(Delta, n = 2, smax = 1):
    superop = to_super(Qobj(np.zeros((2,2)).astype(np.complex128)))
    total_error = 0
    M = np.array([[np.sqrt(np.sqrt(3)/2), 0], [-1/np.sqrt(2*np.sqrt(3)), np.sqrt(2/np.sqrt(3))]])
    Sn_gate = Qobj([[1,0],[0,1j**n]])
    
    Sn_plus = [np.array([[1,0],[0,1]]), np.array([[-1,0],[0,-1]])]
    Sn_minus = []

    s_range = range(-smax, smax+1)
    s_done = []
    for s1, s2, spr1, spr2 in itertools.product(s_range,s_range,s_range,s_range):
        s_vec_full = (s1, s2, spr1, spr2)
        if s_vec_full in s_done:
            continue
        else:
            factor, error = int_hex_phase_n_patch(Delta, s1, s2, spr1, spr2, n)
            total_error = max(total_error, error)
            
            for T in Sn_plus:
                s_vec_i = T @ np.array([[s1], [s2]])
                spr_vec_i = T @ np.array([[spr1], [spr2]])
                s_vec = [s_vec_i[0][0], s_vec_i[1][0]]
                spr_vec = [spr_vec_i[0][0], spr_vec_i[1][0]]
                
                s_vec_full = (s_vec[0], s_vec[1], spr_vec[0], spr_vec[1])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += factor * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                
                s_swap_vec_full = (spr_vec[0], spr_vec[1], s_vec[0], s_vec[1])
                
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
            
            for T in Sn_minus:
                s_vec_i = T @ np.array([[s1], [s2]])
                spr_vec_i = T @ np.array([[spr1], [spr2]])
                s_vec = [s_vec_i[0][0], s_vec_i[1][0]]
                spr_vec = [spr_vec_i[0][0], spr_vec_i[1][0]]
                
                s_vec_full = (s_vec[0], s_vec[1], spr_vec[0], spr_vec[1])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                    
                s_swap_vec_full = (spr_vec[0], spr_vec[1], s_vec[0], s_vec[1])
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += factor * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
                    
    return sprepost(Sn_gate, Sn_gate.dag()) * superop, error

def half_int_CZ_square_patch(Delta, s_vec_full):
    X = np.array([[2,-1],[-1,1]])
    Omega = np.array([[0,1],[-1,0]])
    MCz = np.array([[1,0,0,0],[0,1,0,0],[0,1,1,0],[1,0,0,1]])
    
    s1, s2, s3, s4, spr1, spr2, spr3, spr4 = s_vec_full
    s_vec = np.array([[s1],[s2],[s3],[s4]])
    spr_vec = np.array([[spr1],[spr2],[spr3],[spr4]])
    t_vec = np.sqrt(np.pi) * MCz @ s_vec
    tpr_vec = np.sqrt(np.pi) * MCz @ spr_vec
    
    def real_f(v1, v2):
        v = np.array([[v1], [v2]])
        u = np.array([[v1 + t_vec[0,0]], [v2 + t_vec[3,0]]])
        upr = np.array([[v1 + tpr_vec[0,0]], [v2 + tpr_vec[3,0]]])
        dif = np.array([[t_vec[1,0] - tpr_vec[1,0]], [t_vec[2,0] - tpr_vec[2,0]]])
        exponent = u.T @ X @ u + upr.T @ X @ upr
        exponent *= -1/(4*np.tanh(Delta**2/2))
        symp = v.T @ Omega @ dif
        return (np.exp(exponent) * np.cos(symp/2))[0,0]
    
    def imag_f(v1, v2):
        v = np.array([[v1], [v2]])
        u = np.array([[v1 + t_vec[0,0]], [v2 + t_vec[3,0]]])
        upr = np.array([[v1 + tpr_vec[0,0]], [v2 + tpr_vec[3,0]]])
        dif = np.array([[t_vec[1,0] - tpr_vec[1,0]], [t_vec[2,0] - tpr_vec[2,0]]])
        exponent = u.T @ X @ u + upr.T @ X @ upr
        exponent *= -1/(4*np.tanh(Delta**2/2))
        symp = v.T @ Omega @ dif
        return (np.exp(exponent) * np.sin(symp/2))[0,0]
    
    x_max = np.sqrt(np.pi)/2
    
    real_int, real_error = integrate.dblquad(real_f, -x_max, x_max, -x_max, x_max)
    imag_int, imag_error = integrate.dblquad(imag_f, -x_max, x_max, -x_max, x_max)
    
    return real_int + 1j*imag_int, real_error + imag_error

def id_2_superop(Delta, smax = 1):
    superop = id_superop(Delta, smax)
    return super_tensor(superop, superop)

def id_2_hex_superop(Delta, smax = 1):
    superop = id_hex_superop(Delta, smax)[0]
    return super_tensor(superop, superop)

def CZ_sq_superop(Delta, smax = 1):
    zero_mat = Qobj(np.zeros((2,2)).astype(np.complex128))
    superop = to_super(tensor(zero_mat, zero_mat))
    total_error = 0
    gate = tensor(qeye(2), qeye(2)) - tensor(qeye(2) - sigmaz(), qeye(2) - sigmaz())/2
    
    K_ints = np.zeros([2*smax + 1]*8).astype(np.complex128)
    K_errors = np.zeros([2*smax + 1]*8).astype(np.complex128)
    s_range = range(-smax, smax+1)
    s_done = []
    for s_vec_full in itertools.product(s_range, s_range, s_range, s_range, s_range, s_range, s_range, s_range):
        if s_vec_full in s_done:
            continue
        else:
            factor, error = half_int_CZ_square_patch(Delta, s_vec_full)
            s_swap_vec_full = (s_vec_full[4], s_vec_full[5], s_vec_full[6], s_vec_full[7],
                              s_vec_full[0], s_vec_full[1], s_vec_full[2], s_vec_full[3])
            s_neg_vec_full = (-s_vec_full[0], -s_vec_full[1], -s_vec_full[2], -s_vec_full[3],
                             -s_vec_full[4], -s_vec_full[5], -s_vec_full[6], -s_vec_full[7])
            s_neg_swap_vec_full = (-s_vec_full[4], -s_vec_full[5], -s_vec_full[6], -s_vec_full[7],
                                  -s_vec_full[0], -s_vec_full[1], -s_vec_full[2], -s_vec_full[3])
            K_ints[s_vec_full] = factor
            K_errors[s_vec_full] = error
            K_ints[s_swap_vec_full] = np.conj(factor)
            K_errors[s_swap_vec_full] = error
            K_ints[s_neg_vec_full] = factor
            K_errors[s_neg_vec_full] = error
            K_ints[s_neg_swap_vec_full] = np.conj(factor)
            K_errors[s_neg_swap_vec_full] = error
            s_done.append(s_vec_full)
            s_done.append(s_swap_vec_full)
            s_done.append(s_neg_vec_full)
            s_done.append(s_neg_swap_vec_full)
    
    for s_vec_full in itertools.product(s_range, s_range, s_range, s_range, s_range, s_range, s_range, s_range):
        s2_vec_full = (s_vec_full[1], s_vec_full[0], s_vec_full[3], s_vec_full[2],
                      s_vec_full[5], s_vec_full[4], s_vec_full[7], s_vec_full[6])
        s_vec = np.array(s_vec_full[0:4])
        spr_vec = np.array(s_vec_full[4:8])
        superop += K_ints[s_vec_full] * K_ints[s2_vec_full] * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
        new_error = K_errors[s_vec_full] * np.abs(K_ints[s2_vec_full]) + K_errors[s2_vec_full] * np.abs(K_ints[s_vec_full])
        total_error = max(total_error, new_error)
    
    return to_super(gate) * superop, total_error

#code for the two-qubit hexagonal CZ gate.

def int_CZ_hex_patch(Delta, s_vec_full, epsabs = 1.49 * 10**(-8)):
    hexalpha = np.exp(-np.pi*1j/6)*np.sqrt(np.pi/np.sqrt(3))
    hexbeta = 1j*np.sqrt(np.pi/np.sqrt(3))
    alpha1 = np.sqrt(2)*np.array([[np.real(hexalpha)], [0], [np.imag(hexalpha)], [0]])
    beta1 = np.sqrt(2)*np.array([[np.real(hexbeta)], [0], [np.imag(hexbeta)], [0]])
    alpha2 = np.sqrt(2)*np.array([[0], [np.real(hexalpha)], [0], [np.imag(hexalpha)]])
    beta2 = np.sqrt(2)*np.array([[0], [np.real(hexbeta)], [0], [np.imag(hexbeta)]])
    MS = np.array([[1,0,0,0],[0,1,0,0],[0,2/np.sqrt(3),1,0],[2/np.sqrt(3),0,0,1]])
    MSinv = np.linalg.inv(MS)
    MS_metric = MSinv.T @ MSinv
    Omega = np.array([[0,0,1,0],[0,0,0,1],[-1,0,0,0],[0,-1,0,0]])
    
    s1, s2, s3, s4, spr1, spr2, spr3, spr4 = s_vec_full
    
    t = MS @ (s1*alpha1 + s2*alpha2 + s3*beta1 + s4*beta2)
    tpr = MS @ (spr1*alpha1 + spr2*alpha2 + spr3*beta1 + spr4*beta2)
    def real_f(v1, v2, v3, v4):
        v = np.array([[v1],[v2],[v3],[v4]])
        u = v + t
        upr = v + tpr
        exponent = (- u.T @ MS_metric @ u - upr.T @ MS_metric @ upr)[0,0]
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v.T @ Omega @ (t-tpr)
        return np.exp(exponent) * np.cos(symp/2)
    
    def imag_f(v1, v2, v3, v4):
        v = np.array([[v1],[v2],[v3],[v4]])
        u = v + t
        upr = v + tpr
        exponent = (- u.T @ MS_metric @ u - upr.T @ MS_metric @ upr)[0,0]
        exponent *= 1/(4*np.tanh(Delta**2/2))
        symp = v.T @ Omega @ (t-tpr)
        return np.exp(exponent) * np.sin(symp/2)
    
    p_range = (-np.sqrt(np.pi/(2*np.sqrt(3))),np.sqrt(np.pi/(2*np.sqrt(3))))
    q_range = lambda y: (np.abs(y)/np.sqrt(3) - np.sqrt(2*np.pi/(3*np.sqrt(3))),
                       -np.abs(y)/np.sqrt(3) + np.sqrt(2*np.pi/(3*np.sqrt(3))))
    
    ranges = [lambda v2, v3, v4: q_range(v3), lambda v3,v4: q_range(v4), p_range, p_range]
    
    real_int, real_error = integrate.nquad(real_f, ranges, opts = {'epsabs': epsabs, 'epsrel': 0})
    imag_int, imag_error = integrate.nquad(imag_f, ranges, opts = {'epsabs': epsabs, 'epsrel': 0})
    
    return real_int + 1j*imag_int, real_error + imag_error

def CZ_hex_superop(Delta, smax = 1, epsabs = 1.49*10**(-8)):
    zero_mat = Qobj(np.zeros((2,2)).astype(np.complex128))
    superop = to_super(tensor(zero_mat, zero_mat))
    total_error = 0
    M = np.array([[np.sqrt(np.sqrt(3)/2), 0, 0, 0],
                  [0, np.sqrt(np.sqrt(3)/2), 0, 0],
                  [-1/np.sqrt(2*np.sqrt(3)), 0, np.sqrt(2/np.sqrt(3)), 0],
                  [0, -1/np.sqrt(2*np.sqrt(3)), 0, np.sqrt(2/np.sqrt(3))]])
    gate = tensor(qeye(2), qeye(2)) - tensor(qeye(2) - sigmaz(), qeye(2) - sigmaz())/2
    Rgate = np.array([[1,0,0,0],[0,1,0,0],[0,1,1,0],[1,0,0,1]])
    Rgate_inv = np.array([[1,0,0,0],[0,1,0,0],[0,-1,1,0],[-1,0,0,1]])
    
    r01j = Rgate_inv @ np.array([[1,0,-1,0],[0,1,0,0],[1,0,0,0],[0,0,0,1]]) @ Rgate
    r10j = Rgate_inv @ np.array([[1,0,0,0],[0,1,0,-1],[0,0,1,0],[0,1,0,0]]) @ Rgate
    sj = Rgate_inv @ np.array([[1,0,0,0],[0,1,0,0],[1,0,-1,0],[0,1,0,-1]]) @ Rgate
    tj = Rgate_inv @ np.array([[0,1,0,0],[1,0,0,0],[0,0,0,1],[0,0,1,0]]) @ Rgate
    J_plus = []
    J_minus = []
    r0sj = [np.linalg.matrix_power(r01j, i) for i in range(6)]
    rs0j = [np.linalg.matrix_power(r10j, i) for i in range(6)]
    tsj = [np.identity(4).astype(np.int32), tj]
    for i, j, k in itertools.product(range(6), range(6), range(2)):
        rt = r0sj[i] @ rs0j[j] @ tsj[k]
        test1 = rt.T @ M.T @ M @ rt @ np.linalg.inv(M.T @ M) - np.identity(4)
        test2 = sj.T @ rt.T @ M.T @ M @ rt @ sj @ np.linalg.inv(M.T @ M) - np.identity(4)
        if (np.abs(test1) < 10**-10).all():
            J_plus.append(rt)
        if (np.abs(test2) < 10**-10).all():
            J_minus.append(rt @ sj)
    s_range = range(-smax, smax+1)
        
    s_full_list = []
    def s_metric(s_list):
        to_sqrt=0
        for j in range(2):
            to_sqrt += s_list[j]**2 - s_list[j]*s_list[j+2] + s_list[j+2]**2
        return np.sqrt(to_sqrt)

    for s_list in itertools.product(s_range,s_range,s_range,s_range):
        if s_metric(s_list) < 1.01:
            new_s_1 = (s_list[0], s_list[1], s_list[2], s_list[3], 0, 0, 0, 0)
            new_s_2 = (0, 0, 0, 0, s_list[0], s_list[1], s_list[2], s_list[3])
            new_s_3 = (s_list[0], s_list[1], s_list[2], s_list[3], s_list[0], s_list[1], s_list[2], s_list[3])
            s_full_list.append(new_s_1)
            s_full_list.append(new_s_2)
            s_full_list.append(new_s_3)
    
    s_done = []
    for s_vec_full_it in s_full_list:
        #itertools.product(s_range,s_range,s_range,s_range,s_range,s_range,s_range,s_range):
        if s_vec_full_it in s_done:
            continue
        else:
            print('Im doin an integral', s_vec_full_it)
            factor, error = int_CZ_hex_patch(Delta, s_vec_full_it, epsabs = epsabs)
            print('I just finished an integral', s_vec_full_it, factor)
            total_error = max(total_error, error)
            s1, s2, s3, s4, spr1, spr2, spr3, spr4 = s_vec_full_it
            
            for T in J_plus:
                s_vec_i = T @ np.array([[s1], [s2], [s3], [s4]])
                spr_vec_i = T @ np.array([[spr1], [spr2], [spr3], [spr4]])
                s_vec = [s_vec_i[i][0] for i in range(len(s_vec_i))]
                spr_vec = [spr_vec_i[i][0] for i in range(len(spr_vec_i))]
                
                s_vec_full = (s_vec[0], s_vec[1], s_vec[2], s_vec[3], spr_vec[0], spr_vec[1], spr_vec[2], spr_vec[3])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += factor * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                
                s_swap_vec_full = (spr_vec[0], spr_vec[1], spr_vec[2], spr_vec[3] , s_vec[0], s_vec[1], s_vec[2], s_vec[3])
                
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
            
            for T in J_minus:
                s_vec_i = T @ np.array([[s1], [s2], [s3], [s4]])
                spr_vec_i = T @ np.array([[spr1], [spr2], [spr3], [spr4]])
                s_vec = [s_vec_i[i][0] for i in range(len(s_vec_i))]
                spr_vec = [spr_vec_i[i][0] for i in range(len(spr_vec_i))]
                
                s_vec_full = (s_vec[0], s_vec[1], s_vec[2], s_vec[3], spr_vec[0], spr_vec[1], spr_vec[2], spr_vec[3])
                if s_vec_full not in s_done:
                    s_done.append(s_vec_full)
                    superop += np.conj(factor) * sprepost(vec_to_pauli(s_vec), vec_to_pauli(spr_vec))
                
                s_swap_vec_full = (spr_vec[0], spr_vec[1], spr_vec[2], spr_vec[3] , s_vec[0], s_vec[1], s_vec[2], s_vec[3])
                
                if s_swap_vec_full not in s_done:
                    s_done.append(s_swap_vec_full)
                    superop += factor * sprepost(vec_to_pauli(spr_vec), vec_to_pauli(s_vec))
                    
    return sprepost(gate, gate.dag()) * superop, error

def sq_loss(Delta, gamma, smax):
    superop = to_super(Qobj(np.zeros((2,2)).astype(np.complex128)))
    total_error = 0
    vectors_list = []
    integral_list = []
    error_list = []
    f1_num = - (np.pi * (1 + np.exp(2*Delta**2) + 2*np.exp(Delta**2)*np.sqrt(1-gamma) - gamma))
    f1_den = 2 * (-1 + np.exp(2*Delta**2) + gamma)
    f1 = f1_num / f1_den
    f2 = 2*f1*gamma/(-1 + np.exp(2*Delta**2) + gamma)
    pref = np.sqrt(np.pi)/(2j * np.sqrt(-2*f1 + f2))
    
    def inside(s1, s2, t1, t2, i):
        num1 = 1j*np.pi*(s2 - t2) + 2*f1*(i + s1 + t1)
        num2 = - (i + s1 + 1j*s2 + t1 - 1j*t2) * f2
        deno = 2j * np.sqrt(-4*f1 + 2*f2)
        return (num1 + num2)/deno
    
    def int_func(s1, s2, t1, t2):
        part1 = np.pi**2 * (s2 - t2)**2
        part2 = 4 * f1**2 * (s1 - t1)**2
        part3 = 2 * np.pi * (s2 - t2) * (1j*s1 - s2 + 1j*t1 + t2) * f2
        part4 = f2**2 * (-s1**2 + (-s2 + 1j*t1 + t2)**2 + 2*s1*(-1j*s2 + t1 + 1j*t2))
        part5 = -4j * f1 * (s1 + t1) * (s2 - t2) * (np.pi - f2)
        denom = 16*f1 - 8*f2
        exponent = np.exp((part1 + part2 + part3 + part4 + part5)/denom)
        erfs = -sp.erfi(inside(s1,s2,t1,t2,-1)) + sp.erfi(inside(s1,s2,t1,t2,1))
        return pref * exponent * erfs
        
    for s1 in range(-smax, smax+1):
        for s2 in range(-smax, smax+1):
            for t1 in range(-smax, smax+1):
                for t2 in range(-smax, smax+1):
                    pref2 = np.exp(1j * f2 * (s1*t2 - t1*s2) / 2)
                    term = pref2 * int_func(s1, s2, t1, t2) * np.conj(int_func(s2, s1, t2, t1))
                    superop += term * sprepost(vec_to_pauli([s1,s2]), vec_to_pauli([t1,t2]))
                    
    return superop

def sq_dephasing(Delta, sigma, smax, epsabs = 1.49e-8, epsrel = 1.49e-8):
    superop = to_super(Qobj(np.zeros((2,2)).astype(np.complex128)))
    s_range = range(-smax, smax+1)
    vector_list = []
    integral_list = np.zeros((2*smax+1,2*smax+1,2*smax+1,2*smax+1)).astype(np.complex128)
    
    def exponent(phi, s1, s2, t1, t2):
        cmin = 1/np.tanh((Delta**2 - 1j*phi)/2)
        cplus = 1/np.tanh((Delta**2 + 1j*phi)/2)
        part1 = -cmin * s1**2 - cplus * t1**2
        part2 = cmin * s1 + cplus * t1 - 1j*(s2 - t2)
        part3 = cmin + cplus
        return (np.pi/4) * (part1 + part2**2 / part3)
    
    def erfonent(phi, s1, s2, t1, t2, X):
        cmin = 1/np.tanh((Delta**2 - 1j*phi)/2)
        cplus = 1/np.tanh((Delta**2 + 1j*phi)/2)
        part1 = np.sqrt(cmin + cplus)
        part2 = cmin * s1 + cplus * t1 - 1j*(s2 - t2)
        part3 = np.sqrt(cmin + cplus)
        return X*np.sqrt(np.pi)/4 * part1 + np.sqrt(np.pi)/2 * part2/part3
    
    def int_func(phi, s1, s2, t1, t2):
        prefac = np.sqrt((np.cosh(Delta**2) - np.cos(phi))/(4*np.sinh(Delta**2)))
        erfs = sp.erf(erfonent(phi, s1,s2,t1,t2, +1)) - sp.erf(erfonent(phi, s1,s2,t1,t2, -1))
        exps = np.exp(exponent(phi, s1,s2,t1,t2))
        return prefac * erfs * exps
    
    for s1,s2,t1,t2 in itertools.product(s_range,s_range,s_range,s_range):
        def integrand(phi):
            prefac = np.exp(-phi**2/(2*sigma**2)) / (np.sqrt(2*np.pi*sigma**2) * (1 - 2*np.exp(-Delta**2)*np.cos(phi) + np.exp(-2*Delta**2))) #made an ad hoc change here, dunno if it's correct
            return prefac * int_func(phi, s1, s2, t1, t2) * np.conj(int_func(phi, s2, s1, t2, t1))
        
        if sigma < 10**(-8):
            term = int_func(0, s1, s2, t1, t2) * np.conj(int_func(0, s2, s1, t2, t1))
        else:
            if (t1, t2, s1, s2) in vector_list:
                term = np.conj(integral_list[t1, t2, s1, s2])
            else:
                term1 = integrate.quad(lambda x: np.real(integrand(x)), -np.inf, np.inf, epsabs=epsabs, epsrel=epsrel)[0]
                term2 = 1j*integrate.quad(lambda x: np.imag(integrand(x)), -np.inf, np.inf, epsabs=epsabs, epsrel=epsrel)[0]
                term = term1 + term2
                vector_list.append((s1, s2, t1, t2))
                integral_list[s1, s2, t1, t2] = term
        
        superop += term * sprepost(vec_to_pauli([s1, s2]), vec_to_pauli([t1, t2]))
    
    return superop

def noise_error_est(sigma, n, a, d):
    '''
    Gives the average gate infidelity estimate for an n-mode Gaussian noise map with diagonal variance sigma over a
        patch of distance d and degeneracy a
    '''
    return 2**n/(2**n+1)*a*sp.erfc(d/(np.sqrt(8)*sigma))

def dephasing_error_est(Delta, sigma_d, a, d, sigma_g = None, useBessel = False):
    '''
    Gives the average gate infidelity estimate for a single-mode dephasing noise map (variance sigma_d) composed with
        a single-mode phase-symmetric Gaussian noise map (with variance sigma_g) applied to an approximate GKP
        codestate (Delta) and decoded over a patch of distance d and degeneracy a
    useBessel uses a fourth-order expansion of the exponent around x = 0 to calculate the infidelity. Recommended for
        sub-critical calculations but not super-critical.
    '''
    if not useBessel:
        if sigma_g is None:
            sigma_g = Delta/np.sqrt(2)
        elif sigma_g - Delta/np.sqrt(2) < -10**(-10):
            print('Warning: sigma_g in dephasing_error_est is less than Delta/sqrt(2); I have set it to Delta/sqrt(2) for your calculation.')
            sigma_g = Delta/np.sqrt(2)

        if sigma_d < 10**(-10):
            return noise_error_est(sigma_g, 1, a, d)
        else:
            sigma_crit = np.sqrt(8)*Delta*sigma_g**2/d
            if sigma_d > sigma_crit:

                prefac = 2**(7/4) * a * sigma_d / (3*np.sqrt(np.pi*d*Delta*(sigma_d - sigma_crit)))
                exponent = -Delta*d*(1-sigma_crit/(2*sigma_d))/(np.sqrt(2)*sigma_d)
                return prefac * np.exp(exponent)
            elif sigma_d < sigma_crit:

                prefac = 16 * a * Delta * sigma_g**3 / (3*d**2*np.sqrt(np.pi*(sigma_crit**2 - sigma_d**2)))
                exponent = -d**2/(8*sigma_g**2)
                return prefac * np.exp(exponent)
            else:
                return 0
    else:
        if sigma_g is None:
            sigma_g = Delta/np.sqrt(2)
        elif sigma_g - Delta/np.sqrt(2) < -10**(-10):
            print('Warning: sigma_g in dephasing_error_est is less than Delta/sqrt(2); I have set it to Delta/sqrt(2) for your calculation.')
            sigma_g = Delta/np.sqrt(2)

        if sigma_d < 10**(-10):
            return noise_error_est(sigma_g, 1, a, d)
        else:
            c4 = d**2 / (32 * sigma_g**6 * Delta**4)
            c2 = (d**2 / (sigma_g**4 * Delta**2) - 8/sigma_d**2)/16
            c0 = -d**2 / (8 * sigma_g**2)
            cc = c2**2/(8*c4)
            h0 = 2*a*sigma_g/(d*np.pi*sigma_d)
            hp = 2**(1/4)*a/(np.pi*np.sqrt(d*sigma_d*Delta))
            sigma_crit = np.sqrt(8)*Delta*sigma_g**2/d
            if np.abs(sigma_d - sigma_crit) < 10**(-10):
                prefac = 2*sp.gamma(5/4)/c4**(1/4)
                return 2/3 * prefac * h0 * np.exp(c0)
            elif sigma_d > sigma_crit:
                prefac = np.pi*np.sqrt(c2/(8*c4))
                return 2/3 * prefac * hp * np.exp(cc + c0) * (sp.iv(-1/4,cc) + sp.iv(1/4,cc))
            elif sigma_d < sigma_crit:
                prefac = np.sqrt(-c2/c4)/2
                return 2/3 * prefac * h0 * np.exp(cc + c0) * sp.kv(1/4,cc)
            else:
                return 0

LOOKUP_TABLE = np.array([
    1, 1, 2, 6, 24, 120, 720, 5040, 40320,
    362880, 3628800, 39916800, 479001600,
    6227020800, 87178291200, 1307674368000,
    20922789888000, 355687428096000, 6402373705728000,
    121645100408832000, 2432902008176640000], dtype='int64')

@nb.njit(fastmath=True)
def fast_factorial(n):
    if n <= 20:
        return LOOKUP_TABLE[n]
    else:
        fact = LOOKUP_TABLE[20]
        for i in range(21, n+1):
            fact *= i
        return fact

@nb.njit(fastmath=True)
def w_function(z):
    # implements https://ris.utwente.nl/ws/files/6769012/p38-poppe.pdf
    x = np.abs(np.real(z))
    y = np.abs(np.imag(z))
    Q1_z = x + 1j*y
    rho = np.sqrt((x/6.3)**2 + (y/4.4)**2)
    if rho >= 1.0:
        nu = round(np.ceil(3 + 1442/(26*rho + 77)))
        N = 0
        h = 0
        r = 0 + 0j
        for n in range(nu, -1, -1):
            #r is current r_n
            r = 1/(2*(h-1j*Q1_z+(n+1)*r))
            #r has now been updated to r_(n-1)
        Q1_value = 2 * r / np.sqrt(np.pi)
    elif rho > 0.292:
        s_function = (1 - y/4.4) * np.sqrt(1 - rho**2)
        nu = round(np.ceil(16 + 26*s_function))
        N = round(np.floor(7 + 34*s_function))
        h = 1.88*s_function
        r = 0 + 0j
        s = 0 + 0j
        for n in range(nu, -1, -1):
            #r is current r_n
            r = 1/(2*(h-1j*Q1_z+(n+1)*r))
            #r has now been updated to r_(n-1)
            #s is currently s_n
            if n <= N:
                s = r * ((2*h)**n + s)
            #s has been updated to s_(n-1)
        Q1_value = 2 * s / np.sqrt(np.pi)
    else:
        s_prime_function = (1 - 0.85*y/4.4) * rho
        N = round(np.ceil(6 + 72 * s_prime_function))
        Q1_value = 0
        for n in range(N+1):
            Q1_value += Q1_z**(2*n+1)/(fast_factorial(n) * (2*n+1))
        Q1_value *= 2j/np.sqrt(np.pi)
        Q1_value += 1
        Q1_value *= np.exp(-Q1_z**2)
    if np.real(z) >= 0 and np.imag(z) >= 0:
        return Q1_value
    elif np.real(z) < 0 and np.imag(z) >= 0:
        return np.conj(Q1_value)
    elif np.real(z) < 0 and np.imag(z) < 0:
        return 2*np.exp(-Q1_z**2) - Q1_value
    else:
        return 2*np.exp(-np.conj(Q1_z)**2) - np.conj(Q1_value)

@nb.njit(fastmath=True)
def my_erfc_function(z):
    return np.exp(- z**2) * w_function(1j * z)

@nb.njit(fastmath=True)
def numerator_and_denominator_terms(Delta, M, j, k):
    temp1 = -np.pi*np.exp(-1j*np.pi*(j**2 - k**2)/(2*M))
    temp2 = (1 - np.exp(1j*np.pi*j/M - Delta**2)) * (1 - np.exp(-1j*np.pi*k/M - Delta**2))
    temp3 = my_erfc_function(np.sqrt(-np.pi/16 * (1/np.tanh(1j*np.pi*j/(2*M) - Delta**2/2) + 1/np.tanh(-1j*np.pi*k/(2*M) - Delta**2/2))))
    temp4 = 1/np.tanh(1j*np.pi*j/(2*M) - Delta**2/2) + 1/np.tanh(-1j*np.pi*k/(2*M) - Delta**2/2)
    return np.array([(2 * temp1 * temp3) / (temp2 * temp4), (temp1) / (temp2 * temp4)], dtype = np.complex128)
    
@nb.njit(fastmath=True)
def _Kerr_average_gate_infidelity_fast(Delta,M):
    numerator_and_denominator = np.zeros((2), dtype = np.complex128)
    for j in range(2*M):
        numerator_and_denominator += numerator_and_denominator_terms(Delta, M, j, j)
        for k in range(j):
            numerator_and_denominator += 2*np.real(numerator_and_denominator_terms(Delta, M, j, k))
    return np.abs(2/3 * numerator_and_denominator[0]/numerator_and_denominator[1])

def Kerr_average_gate_infidelity(Delta, M):
    return _Kerr_average_gate_infidelity_fast(np.float64(Delta), int(M))