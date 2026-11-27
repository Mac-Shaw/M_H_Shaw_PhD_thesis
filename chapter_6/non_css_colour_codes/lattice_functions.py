import numpy as np
from itertools import product

"""
Just copying some functions from Agrell, Erik, et al. "Closest point search in lattices." IEEE transactions on information theory 48.8 (2002): 2201-2214.
https://www2.ensc.sfu.ca/people/faculty/cavers/ENSC805/readings/48it08-agrell.pdf#:~:text=Abstract%E2%80%94%20In%20this%20semitutorial%20paper%2C%20a%20comprehensive%20survey,uni-fied%20framework%2C%20and%20differences%20between%20them%20are%20elucidated.
"""

def sgn_star(x):
    if x <= 0:
        return -1
    else:
        return 1
        
def decode(H, x):
    """
    Algorithm Decode on p2205 of Agrell et al.
    """
    n = H.shape[0]
    bestdist = np.inf
    k = n
    dist = np.zeros((n))
    e = np.zeros((n,n))
    u = np.zeros((n))
    step = np.zeros((n))
    e[k-1,:] = x@H
    u[k-1] = np.round(e[k-1,k-1])
    y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
    step[k-1] = sgn_star(y)
    while True:
        newdist = dist[k-1] + y**2
        if newdist < bestdist:
            if k != 1:
                for i in range(1,k):
                    e[k-2,i-1] = e[k-1,i-1] - y*H[k-1,i-1]
                k += -1
                dist[k-1] = newdist
                u[k-1] = np.round(e[k-1,k-1])
                y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
                step[k-1] = sgn_star(y)
            else:
                u_hat = np.copy(u)
                bestdist = newdist
                k += 1
                u[k-1] = u[k-1] + step[k-1]
                y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
                step[k-1] = -step[k-1] - sgn_star(step[k-1])
        else:
            if k == n:
                return u_hat
            else:
                k = k+1
                u[k-1] = u[k-1] + step[k-1]
                y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
                step[k-1] = -step[k-1] - sgn_star(step[k-1])

def closest_point(G, x):
    """
    Algorithm ClosestPoint on p2206 of Agrell et al.
    """
    QT_i, G3T_i = np.linalg.qr(G.T)
    Q = np.zeros(QT_i.T.shape)
    G3 = np.zeros(G3T_i.T.shape)
    for i in range(G3T_i.shape[0]):
        if G3T_i[i,i] < 0:
            Q[i,:] = -QT_i.T[i,:]
            G3[:,i] = -G3T_i.T[:,i]
        else:
            Q[i,:] = QT_i.T[i,:]
            G3[:,i] = G3T_i.T[:,i]
    H3 = np.linalg.inv(G3)
    x3 = x@(Q.T)
    u3_hat = decode(H3, x3)
    return u3_hat @ G

def decode_all(H, x, allow_same_point = False):
    """
    Algorithm Decode on p2205 of Agrell et al, with modifications described
        on p2209 to be appropriate for the AllClosestPoints algorithm.
    """
    U_hat = []
    n = H.shape[0]
    bestdist = np.inf
    k = n
    dist = np.zeros((n))
    e = np.zeros((n,n))
    u = np.zeros((n))
    step = np.zeros((n))
    e[k-1,:] = x@H
    u[k-1] = np.round(e[k-1,k-1])
    y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
    step[k-1] = sgn_star(y)
    while True:
        newdist = dist[k-1] + y**2
        if newdist < bestdist*(1.0 + 10**(-10)):
            if k != 1:
                for i in range(1,k):
                    e[k-2,i-1] = e[k-1,i-1] - y*H[k-1,i-1]
                k += -1
                dist[k-1] = newdist
                u[k-1] = np.round(e[k-1,k-1])
                y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
                step[k-1] = sgn_star(y)
            else:
                if allow_same_point or np.abs(newdist) > 10**(-10):
                    U_hat.append(np.copy(u))
                    bestdist = min(bestdist, newdist)
                u[k-1] = u[k-1] + step[k-1]
                y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
                step[k-1] = -step[k-1] - sgn_star(step[k-1])
        else:
            if k == n:
                return U_hat
            else:
                k = k+1
                u[k-1] = u[k-1] + step[k-1]
                y = (e[k-1,k-1] - u[k-1]) / H[k-1,k-1]
                step[k-1] = -step[k-1] - sgn_star(step[k-1])

def all_closest_points(G, x, allow_same_point = False):
    """
    Algorithm AllClosestPoints on p2209 of Agrell et al.
    """
    QT_i, G3T_i = np.linalg.qr(G.T)
    Q = np.zeros(QT_i.T.shape)
    G3 = np.zeros(G3T_i.T.shape)
    for i in range(G3T_i.shape[0]):
        if G3T_i[i,i] < 0:
            Q[i,:] = -QT_i.T[i,:]
            G3[:,i] = -G3T_i.T[:,i]
        else:
            Q[i,:] = QT_i.T[i,:]
            G3[:,i] = G3T_i.T[:,i]
    H3 = np.linalg.inv(G3)
    x3 = x@(Q.T)
    U3_hat = decode_all(H3, x3, allow_same_point = allow_same_point)
    lengths = [np.linalg.norm(u@G - x) for u in U3_hat]
    min_lengths = min(lengths)
    Chi_hat = [U3_hat[i]@G for i in range(len(U3_hat)) if np.abs(lengths[i] - min_lengths) < 10**(-10)]
    return Chi_hat

def relevant_vectors(G):
    mathcal_N = []
    n = G.shape[0]
    for z in product([0.0,0.5], repeat = n):
        if sum(z) < 0.25:
            continue
        s = z @ G
        Chi_hat = all_closest_points(G, s)
        if len(Chi_hat) == 2:
            mathcal_N += [2*x - 2*s for x in Chi_hat]
    return mathcal_N