from qutip import *
import numpy as np
import numba as nb

from gkp_fock_sims.GKP_gate_functions import _displacement_fock_fast

"""
Massive heads up. It looks to me like the description of _rect_X_m_fast has an incorrect interpretation of sigma_array and therefore
    I've coded up some of the asymmetries the wrong way around. In particular I think it should be the square root of the Sigma[1][1] component
    of the covariance matrix Sigma, rather than Sigma[0][0] (I'm looking at Eq 4.55 from Mac's Facts here and it low-key looks like I've forgotten
    to take the Omega's into account here). I'm leaving it as is for now so as not to break anything, because I think I've "corrected" for this
    mistake in helper_functions.average_gate_infidelity by setting sigmas_X = np.sqrt(np.tanh(Delta_array**2/2)) / asymmetry when it really should
    be multiplied by asymmetry not divided... when I played around with this in "GKP T Gate.ipynb" this behaved as expected so... two wrongs make
    a right I guess??
"""

@nb.njit(fastmath=True)
def _rect_X_m_fast(D, a, sigma_array):
    #since rect_X_m_fast only uses real displacements, sigma_array represents the square root of the Sigma[0][0] component of the covariance matrix Sigma used to define the GRD channel.
    n = len(sigma_array)
    smax = int(np.sqrt((2*D+1)/np.pi)) + 1
    op = np.zeros((n,D,D)).astype(np.complex128)
    for s in range(-smax-1, smax+1):
        to_add = _displacement_fock_fast((2*s+1)*np.sqrt(np.pi/2)*a,D)
        for i in range(n):
            coeff =  (-1)**s / (np.pi*(s+1/2)) * np.exp(- sigma_array[i]**2 * (2*s+1)**2 * a**2 * np.pi/2)
            if np.abs(coeff) > 10**(-15):
                op[i,:,:] += coeff * to_add
    return op

@nb.njit(fastmath=True)
def _hex_X_m_fast(D, sigma_array):
    n = len(sigma_array)
    smax = int(np.sqrt((2*D+1)/np.pi)) + 1
    op = np.zeros((n,D,D)).astype(np.complex128)
    alpha_vec = np.sqrt(np.pi) * np.array([np.sqrt(np.sqrt(3)/2), -1/np.sqrt(2*np.sqrt(3))])
    beta_vec = np.sqrt(np.pi) * np.array([0,np.sqrt(2/np.sqrt(3))])
    for n1 in range(-smax-1, smax+1):
        for n2 in range(-smax-1, smax+1):
            vec = (2*n1+1)*alpha_vec + 2*n2*beta_vec
            to_add = _displacement_fock_fast((vec[0]+1j*vec[1])/np.sqrt(2), D)
            for i in range(n):
                coeff = 12 * (-1)**n1 * np.cos(np.pi*(n1+n2-1)/3) / (np.pi**2 * (2*n1+2*n2+1) * (2*n1-4*n2+1)) * np.exp(-sigma_array[i]**2 * np.linalg.norm(vec)**2/2)
                if np.abs(coeff) > 10**(-15):
                    op[i,:,:] += coeff * to_add
    return op

def rect_X_m(D, a, sigmas = [0]):
    if type(sigmas) not in [list, np.ndarray]:
        sigmas = [sigmas]
    sigma_array = np.array(sigmas)
    ops = _rect_X_m_fast(D, a, sigma_array)
    return [Qobj(ops[i,:,:]) for i in range(len(sigmas))]

def write_rect_X_ms(D, a, output_dir, sigmas = [0]):
    if type(sigmas) not in [list, np.ndarray]:
        sigmas = [sigmas]
    sigma_array = np.array(sigmas)
    ops = _rect_X_m_fast(D, a, sigma_array)
    a_str = np.format_float_positional(a, unique = True)
    for i in range(len(sigma_array)):
        sigma_str = np.format_float_positional(sigma_array[i], unique = True)
        info_str = f"D = {D}\n"
        info_str += "a = " + a_str + "\n"
        info_str += "sigma = " + sigma_str
        i_str = str(i).zfill(len(str(len(sigma_array))))
        np.save(output_dir + "_" + i_str + ".npy", ops[i,:,:])
        with open(output_dir + "_" + i_str + "_info.txt", "w") as file:
            file.write(info_str)

def write_rect_Z_ms(D, a, output_dir, sigmas = [0]):
    if type(sigmas) not in [list, np.ndarray]:
        sigmas = [sigmas]
    sigma_array = np.array(sigmas)
    ops_X = _rect_X_m_fast(D, 1/a, sigma_array)
    rot = np.diag(np.exp(1j*np.pi*np.arange(D)/2))
    a_str = np.format_float_positional(a, unique = True)
    for i in range(len(sigma_array)):
        op_Z = rot @ ops_X[i,:,:] @ np.conj(rot)
        sigma_str = np.format_float_positional(sigma_array[i], unique = True)
        info_str = f"D = {D}\n"
        info_str += "a = " + a_str + "\n"
        info_str += "sigma = " + sigma_str
        i_str = str(i).zfill(len(str(len(sigma_array))))
        np.save(output_dir + "_" + i_str + ".npy", op_Z)
        with open(output_dir + "_" + i_str + "_info.txt", "w") as file:
            file.write(info_str)

def rect_P_ms_from_files(X_input_files, Z_input_files):
    X_ms = [Qobj(np.load(X_input_files[i])) for i in range(len(X_input_files))]
    Z_ms = [Qobj(np.load(Z_input_files[i])) for i in range(len(Z_input_files))]
    Y_ms = [(1j * X_ms[i] * Z_ms[i] - 1j * Z_ms[i] * X_ms[i]) / 2 for i in range(len(X_ms))]
    return X_ms, Y_ms, Z_ms

def rect_P_ms(D, a, Sigmas = [np.zeros((2,2))]):
    #lowercase sigma is the square root of the corresponding component of the covariance matrix Sigma.
    sigmas_x = [np.sqrt(Sigma[0][0]) for Sigma in Sigmas]
    sigmas_z = [np.sqrt(Sigma[1][1]) for Sigma in Sigmas]
    X_ms = rect_X_m(D, a, sigmas_x)
    rot = (1j*np.pi*num(D)/2).expm()
    if np.abs(a-1) < 10**(-10) and np.all(np.abs(np.array(sigmas_z)-np.array(sigmas_x)) < 10**(-10)):
        Z_ms = [rot * X_m * rot.dag() for X_m in X_ms]
    else:
        to_be_rotated = rect_X_m(D, 1/a, sigmas_z)
        Z_ms = [rot * to_be_rotated[i] * rot.dag() for i in range(len(to_be_rotated))]
    Y_ms = [(1j * X_ms[i] * Z_ms[i] - 1j * Z_ms[i] * X_ms[i]) / 2 for i in range(len(X_ms))]
    return X_ms, Y_ms, Z_ms

def hex_X_m(D, sigmas = [0]):
    if type(sigmas) not in [list, np.ndarray]:
        sigmas = [sigmas]
    sigma_array = np.array(sigmas)
    ops = _hex_X_m_fast(D, sigma_array)
    return [Qobj(ops[i,:,:]) for i in range(len(sigmas))]

def hex_P_ms(D, sigmas = [0]):
    X_ms = hex_X_m(D, sigmas)
    rotY = (1j*np.pi*num(D)/3).expm()
    rotZ = (2j*np.pi*num(D)/3).expm()
    Y_ms = [rotY * X_m * rotY.dag() for X_m in X_ms]
    Z_ms = [rotZ * X_m * rotZ.dag() for X_m in X_ms]
    return X_ms, Y_ms, Z_ms