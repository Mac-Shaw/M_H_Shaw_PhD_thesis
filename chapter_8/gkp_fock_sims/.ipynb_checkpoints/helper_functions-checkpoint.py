from qutip import *
import numpy as np
from gkp_fock_sims.GKP_state_functions import biased_gkp_codewords
from gkp_fock_sims.GKP_gate_functions import polynomial_phase_gate
from gkp_fock_sims.GKP_measurement_functions import rect_P_ms, rect_P_ms_from_files

def SdB_to_r(SdB):
    return SdB/(20*np.log10(np.exp(1)))

def r_to_SdB(r):
    return r*20*np.log10(np.exp(1))

def SdB_to_Delta(SdB):
    return 10**(-SdB/20)

def Delta_to_SdB(Delta):
    return -20*np.log10(Delta)

def squeezing_parameter(d, state, alpha, beta):
    SX = Qobj((2*alpha*create(3*d) - np.conj(2*alpha)*destroy(3*d)).expm().full()[:d,:d])
    SZ = Qobj((2*beta*create(3*d) - np.conj(2*beta)*destroy(3*d)).expm().full()[:d,:d])
    SX_expec = np.trace(state.dag()*SX*state)
    SZ_expec = np.trace(state.dag()*SX*state)
    Delta_X = np.sqrt(-np.log(np.absolute(SX_expec)**2))/(2*np.absolute(alpha))
    Delta_Z = np.sqrt(-np.log(np.absolute(SZ_expec)**2))/(2*np.absolute(beta))
    return (Delta_X + Delta_Z) / 2

def fock_encoding(d):
    encoding_array = np.zeros((d,2)).astype(np.complex128)
    encoding_array[0,0] = 1+0j
    encoding_array[1,1] = 1+0j
    return Qobj(encoding_array)

def average_gate_infidelity(d,
                            Delta_array,
                            gate_details,
                            asymmetry_array,
                            measurement_files_dict = None,
                            truncation_dimension_must_match = True,
                            only_measurements_from_files = False,
                            noisy_QEC = True
                           ):
    big_d = 3*d
    psis = [basis(2,1), Qobj([[1],[1]]).unit(), Qobj([[1],[1j]]).unit(), basis(2,0)]
    sigmas = [qeye(2), sigmax(), sigmay(), sigmaz()]
    Vs = [(sigmas[0]-sigmas[1]-sigmas[2]-sigmas[3])/2, sigmas[1], sigmas[2], (sigmas[0]-sigmas[1]-sigmas[2]+sigmas[3])/2]
    average_gate_infidelities = np.full((len(Delta_array), len(gate_details), len(asymmetry_array)), 2/3)

    for m in range(len(asymmetry_array)):
        asymmetry = asymmetry_array[m]
        alpha = np.sqrt(np.pi/2) * asymmetry
        beta = 1j*np.sqrt(np.pi/2) / asymmetry

        CV_gates = []
        for j in range(len(gate_details)):
            polynomial = [gate_details[j][0][ell] / (asymmetry**ell) for ell in range(len(gate_details[j][0]))]
            CV_gates.append(polynomial_phase_gate(d, polynomial, exponentiation_d = big_d, output_truncated = True, output_truncation_d = big_d))

        sigmas_X = np.sqrt(np.tanh(Delta_array**2/2)) / asymmetry
        sigmas_Z = np.sqrt(np.tanh(Delta_array**2/2)) * asymmetry

        
        if measurement_files_dict == None:
            measurement_keys = []
        else:
            measurement_keys = list(measurement_files_dict.keys())
        if noisy_QEC:
            P_ms = [[],[],[]]
            check = True
            i = 0
            while check and i < len(Delta_array):
                X_file_found = False
                Z_file_found = False
                j = 0
                while (not (X_file_found and Z_file_found)) and j < len(measurement_keys):
                    dimension_check = (measurement_keys[j][0] == big_d) if truncation_dimension_must_match else (measurement_keys[j][0] >= big_d)
                    if np.all([dimension_check,
                               np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                               np.abs(measurement_keys[j][2] - sigmas_X[i]) < 10**(-10),
                               measurement_keys[j][3] == "X",
                              ]
                             ):
                        X_file_found = True
                        X_file = measurement_files_dict[measurement_keys[j]]
                    elif np.all([dimension_check,
                               np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                               np.abs(measurement_keys[j][2] - sigmas_Z[i]) < 10**(-10),
                               measurement_keys[j][3] == "Z",
                              ]
                             ):
                        Z_file_found = True
                        Z_file = measurement_files_dict[measurement_keys[j]]
                    j += 1
                if X_file_found and Z_file_found:
                    to_append = rect_P_ms_from_files([X_file], [Z_file])
                    P_ms[0].append(Qobj(to_append[0][0][:big_d,:big_d]))
                    P_ms[1].append(Qobj(to_append[1][0][:big_d,:big_d]))
                    P_ms[2].append(Qobj(to_append[2][0][:big_d,:big_d]))
                else:
                    check = False
                i += 1
            if not check:
                if only_measurements_from_files:
                    raise Exception("Measurement file not found while only_measurements_from_files is set to True.")
                else:
                    P_ms = rect_P_ms(big_d, asymmetry, Sigmas = [np.diag([sigmas_X[k]**2, sigmas_Z[k]**2]) for k in range(len(Delta_array))])
        else:
            P_ms = [[],[],[]]
            X_file_found = False
            Z_file_found = False
            j = 0
            while (not (X_file_found and Z_file_found)) and j < len(measurement_keys):
                dimension_check = (measurement_keys[j][0] == big_d) if truncation_dimension_must_match else (measurement_keys[j][0] >= big_d)
                if np.all([dimension_check,
                           np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                           np.abs(measurement_keys[j][2]) < 10**(-10),
                           measurement_keys[j][3] == "X",
                          ]
                         ):
                    X_file_found = True
                    X_file = measurement_files_dict[measurement_keys[j]]
                elif np.all([dimension_check,
                           np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                           np.abs(measurement_keys[j][2]) < 10**(-10),
                           measurement_keys[j][3] == "Z",
                          ]
                         ):
                    Z_file_found = True
                    Z_file = measurement_files_dict[measurement_keys[j]]
                j += 1
            if X_file_found and Z_file_found:
                to_append = rect_P_ms_from_files([X_file], [Z_file])
                P_ms[0].append(Qobj(to_append[0][0][:big_d,:big_d]))
                P_ms[1].append(Qobj(to_append[1][0][:big_d,:big_d]))
                P_ms[2].append(Qobj(to_append[2][0][:big_d,:big_d]))
            else:
                if only_measurements_from_files:
                    raise Exception("Measurement file not found while only_measurements_from_files is set to True.")
                else:
                    P_ms = rect_P_ms(big_d, asymmetry, Sigmas = [np.zeros((2,2))])
        
        for i in range(len(Delta_array)):
            Delta = Delta_array[i]
            Sigma = np.tanh(Delta**2/2)*np.eye(2)
            encoding_operator = biased_gkp_codewords(d, Sigma, alpha, beta)
    
            if noisy_QEC:
                X_m, Y_m, Z_m = P_ms[0][i], P_ms[1][i], P_ms[2][i]
            else:
                X_m, Y_m, Z_m = P_ms[0][0], P_ms[1][0], P_ms[2][0]
            decoded_paulis = [qeye(big_d), X_m, Y_m, Z_m]
        
            for j in range(len(gate_details)):
                qubit_gate = gate_details[j][1]
                for k in range(4):
                    psi_out = CV_gates[j] * (encoding_operator * psis[k])
                    for l in range(4):
                        coeff = expect(qubit_gate.dag() * sigmas[l] * qubit_gate, Vs[k])
                        average_gate_infidelities[i,j,m] += -1/12 * coeff * expect(decoded_paulis[l], psi_out)
    return average_gate_infidelities

def state_fidelity(d,
                            Delta_array,
                            gate_details,
                            asymmetry_array,
                     input_state,
                            measurement_files_dict = None,
                            truncation_dimension_must_match = True,
                            only_measurements_from_files = False,
                            noisy_QEC = True
                           ):
    #input_state should really be a Pauli eigenstate for this to make sense
    big_d = 3*d
    sigmas = [qeye(2), sigmax(), sigmay(), sigmaz()]
    state_fidelities = np.zeros((len(Delta_array), len(gate_details), len(asymmetry_array)))

    for m in range(len(asymmetry_array)):
        asymmetry = asymmetry_array[m]
        alpha = np.sqrt(np.pi/2) * asymmetry
        beta = 1j*np.sqrt(np.pi/2) / asymmetry

        CV_gates = []
        for j in range(len(gate_details)):
            polynomial = [gate_details[j][0][ell] / (asymmetry**ell) for ell in range(len(gate_details[j][0]))]
            CV_gates.append(polynomial_phase_gate(d, polynomial, exponentiation_d = big_d, output_truncated = True, output_truncation_d = big_d))

        sigmas_X = np.sqrt(np.tanh(Delta_array**2/2)) / asymmetry
        sigmas_Z = np.sqrt(np.tanh(Delta_array**2/2)) * asymmetry

        
        if measurement_files_dict == None:
            measurement_keys = []
        else:
            measurement_keys = list(measurement_files_dict.keys())
        if noisy_QEC:
            P_ms = [[],[],[]]
            check = True
            i = 0
            while check and i < len(Delta_array):
                X_file_found = False
                Z_file_found = False
                j = 0
                while (not (X_file_found and Z_file_found)) and j < len(measurement_keys):
                    dimension_check = (measurement_keys[j][0] == big_d) if truncation_dimension_must_match else (measurement_keys[j][0] >= big_d)
                    if np.all([dimension_check,
                               np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                               np.abs(measurement_keys[j][2] - sigmas_X[i]) < 10**(-10),
                               measurement_keys[j][3] == "X",
                              ]
                             ):
                        X_file_found = True
                        X_file = measurement_files_dict[measurement_keys[j]]
                    elif np.all([dimension_check,
                               np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                               np.abs(measurement_keys[j][2] - sigmas_Z[i]) < 10**(-10),
                               measurement_keys[j][3] == "Z",
                              ]
                             ):
                        Z_file_found = True
                        Z_file = measurement_files_dict[measurement_keys[j]]
                    j += 1
                if X_file_found and Z_file_found:
                    to_append = rect_P_ms_from_files([X_file], [Z_file])
                    P_ms[0].append(Qobj(to_append[0][0][:big_d,:big_d]))
                    P_ms[1].append(Qobj(to_append[1][0][:big_d,:big_d]))
                    P_ms[2].append(Qobj(to_append[2][0][:big_d,:big_d]))
                else:
                    check = False
                i += 1
            if not check:
                if only_measurements_from_files:
                    raise Exception("Measurement file not found while only_measurements_from_files is set to True.")
                else:
                    P_ms = rect_P_ms(big_d, asymmetry, Sigmas = [np.diag([sigmas_X[k]**2, sigmas_Z[k]**2]) for k in range(len(Delta_array))])
        else:
            P_ms = [[],[],[]]
            X_file_found = False
            Z_file_found = False
            j = 0
            while (not (X_file_found and Z_file_found)) and j < len(measurement_keys):
                dimension_check = (measurement_keys[j][0] == big_d) if truncation_dimension_must_match else (measurement_keys[j][0] >= big_d)
                if np.all([dimension_check,
                           np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                           np.abs(measurement_keys[j][2]) < 10**(-10),
                           measurement_keys[j][3] == "X",
                          ]
                         ):
                    X_file_found = True
                    X_file = measurement_files_dict[measurement_keys[j]]
                elif np.all([dimension_check,
                           np.abs(measurement_keys[j][1] - asymmetry) < 10**(-10),
                           np.abs(measurement_keys[j][2]) < 10**(-10),
                           measurement_keys[j][3] == "Z",
                          ]
                         ):
                    Z_file_found = True
                    Z_file = measurement_files_dict[measurement_keys[j]]
                j += 1
            if X_file_found and Z_file_found:
                to_append = rect_P_ms_from_files([X_file], [Z_file])
                P_ms[0].append(Qobj(to_append[0][0][:big_d,:big_d]))
                P_ms[1].append(Qobj(to_append[1][0][:big_d,:big_d]))
                P_ms[2].append(Qobj(to_append[2][0][:big_d,:big_d]))
            else:
                if only_measurements_from_files:
                    raise Exception("Measurement file not found while only_measurements_from_files is set to True.")
                else:
                    P_ms = rect_P_ms(big_d, asymmetry, Sigmas = [np.zeros((2,2))])
        
        for i in range(len(Delta_array)):
            Delta = Delta_array[i]
            Sigma = np.tanh(Delta**2/2)*np.eye(2)
            encoding_operator = biased_gkp_codewords(d, Sigma, alpha, beta)
    
            if noisy_QEC:
                X_m, Y_m, Z_m = P_ms[0][i], P_ms[1][i], P_ms[2][i]
            else:
                X_m, Y_m, Z_m = P_ms[0][0], P_ms[1][0], P_ms[2][0]
            decoded_paulis = [qeye(big_d), X_m, Y_m, Z_m]
        
            for j in range(len(gate_details)):
                qubit_gate = gate_details[j][1]
                psi_out = CV_gates[j] * (encoding_operator * input_state)
                for l in range(4):
                    coeff = expect(qubit_gate.dag() * sigmas[l] * qubit_gate, input_state)
                    if np.abs(coeff) > 10**(-10):
                        state_fidelities[i,j,m] += 1/2 * coeff * expect(decoded_paulis[l], psi_out)
    return state_fidelities