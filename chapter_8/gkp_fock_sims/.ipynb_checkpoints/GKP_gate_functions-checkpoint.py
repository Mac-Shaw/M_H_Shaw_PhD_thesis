from qutip import *
import numpy as np
import numba as nb

@nb.njit(fastmath=True)
def _displacement_fock_fast(alpha, dim):
    # Simply takes the fock space exponential of alpha*adag - conj(alpha)*a in a larger hilbert space before truncating to the desired dimension.
    # Seems to work extremely well
    temp_dim = 3*dim
    a = np.diag(np.sqrt(np.arange(1,temp_dim)), k=1)
    quadrature = -1j*alpha*a.transpose() + 1j* np.conj(alpha) * a
    eigensystem = np.linalg.eigh(quadrature)
    temp_displacement = eigensystem[1] @ np.diag(np.exp(1j*eigensystem[0])) @ np.linalg.inv(eigensystem[1])
    return temp_displacement[:dim, :dim]

@nb.njit(fastmath=True)
def _translation_fock_fast(vq, vp, dim):
    # Simply takes the fock space exponential of -1j*vq*p + 1j*vp*q in a larger hilbert space before truncating to the desired dimension.
    # vq and vp may be complex
    temp_dim = 3*dim
    a = np.diag(np.sqrt(np.arange(1,temp_dim).astype(np.complex128)), k=1)
    q = (a.transpose() + a) / np.sqrt(2)
    p = (1j*a.transpose() - 1j*a) / np.sqrt(2)
    quadrature = - vq*p + vp*q
    eigensystem = np.linalg.eig(quadrature)# allows quadrature to be non-Hermitian
    temp_displacement = eigensystem[1] @ np.diag(np.exp(1j*eigensystem[0])) @ np.linalg.inv(eigensystem[1])
    return temp_displacement[:dim, :dim]

@nb.njit(fastmath=True)
def _polynomial_phase_gate_fock_fast(coefficients, dim, exponentiation_d, output_truncated, output_truncation_d):
    a = np.diag(np.sqrt(np.arange(1,exponentiation_d)), k=1)
    q = (a.transpose() + a) / np.sqrt(2)
    polynomial_phase = np.zeros((exponentiation_d,exponentiation_d)).astype(np.complex128)
    for i in range(len(coefficients)):
        polynomial_phase += coefficients[i] * np.linalg.matrix_power(q,i) / (np.sqrt(np.pi)**i)
    eigensystem = np.linalg.eigh(polynomial_phase)
    temp_gate = eigensystem[1] @ np.diag(np.exp(2j*np.pi*eigensystem[0])) @ np.linalg.inv(eigensystem[1])
    if output_truncated:
        truncated_gate = temp_gate[:output_truncation_d, :dim]
    else:
        truncated_gate = temp_gate[:, :dim]
    return truncated_gate

def polynomial_phase_gate(d, coefficients, exponentiation_d = 0, output_truncated = True, output_truncation_d = 0):
    if exponentiation_d == 0:
        exponentiation_d = 3*d
    if output_truncation_d == 0:
        output_truncation_d = d
    typed_coefficients = nb.typed.List()
    [typed_coefficients.append(float(coefficient)) for coefficient in coefficients]
    return Qobj(_polynomial_phase_gate_fock_fast(typed_coefficients, d, exponentiation_d, output_truncated, output_truncation_d))


gate_library = {"I": [[0], qeye(2), r"$\bar{I}$"],
                "Z": [[0,1/2], sigmaz(), r"$\bar{Z}$"],
                "S": [[0,0,1/4], Qobj([[1,0],[0,1j]]), r"$\bar{S}$"],
                "T": [[0,-1/12,1/8,1/12], Qobj([[1,0],[0,np.exp(1j*np.pi/4)]]), r"$\bar{T}$"],
                "T_GKP": [[0,-1/4,1/8,1/4], Qobj([[1,0],[0,np.exp(1j*np.pi/4)]]), r"$\bar{T}_{\mathrm{GKP}}$"],
                "T_4": [[0,0,1/6,0,-1/24], Qobj([[1,0],[0,np.exp(1j*np.pi/4)]]), "r$\bar{T}_{4}$"],
                "sqrt_T": [[0,-1/12,1/24,1/12,1/48], Qobj([[1,0],[0,np.exp(1j*np.pi/8)]]), "r$\overline{\sqrt{T}}$"],
                "sqrt_T_even": [[0,0,1/12,0,-1/48], Qobj([[1,0],[0,np.exp(1j*np.pi/8)]]), "r$\overline{\sqrt{T}}_{\mathrm{even}}$"],
                "4rt_T_plus": [[0,1/60,1/24,-1/48,-1/96,1/240], Qobj([[1,0],[0,np.exp(1j*np.pi/16)]]), "r$\overline{(T^{1/4})}_{+}}$"],
                "4rt_T_minus": [[0,-1/60,1/24,1/48,-1/96,-1/240], Qobj([[1,0],[0,np.exp(1j*np.pi/16)]]), "r$\overline{(T^{1/4})}_{-}$"],
                "8rt_T": [[0,0,17/720,0,-5/576,0,1/1440], Qobj([[1,0],[0,np.exp(1j*np.pi/32)]]), "r$\overline{(T^{1/8})}$"],
                "8rt_T_using_I": [[0], Qobj([[1,0],[0,np.exp(1j*np.pi/32)]]), "Fake "+ r"$\overline{(T^{1/8})}$"],
               }