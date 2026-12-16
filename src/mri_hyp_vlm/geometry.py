### geometry.py: sphere, Euclidean and Lorentz operations ###

import math
import torch
import torch.nn.functional as F

EPS = 1e-6


def exp_map0(v, c):
    """Lorentz exponential map at the origin, returns the space components x_s"""
    sqrt_c = c.sqrt()
    norm = v.norm(dim=-1, keepdim=True).clamp_min(EPS)
    r = (sqrt_c * norm).clamp(max=math.asinh(2 ** 15))            
                                        # prevent sinh overflows for large r
    return torch.sinh(r) / (sqrt_c * norm) * v                    
                                        # x_s = sinh(sqrt(c)||v||) / (sqrt(c)||v||) * v
                                        
                                        
def time_component(x, c):
    """x_t = sqrt(1/c + ||x_s||^2)"""
    return torch.sqrt(1 / c + (x ** 2).sum(-1, keepdim=True))


def lorentz_distance(x, y, c):
    """Geodesic distance between every row of x (n, d) and every row of y (m, d)"""
    inner = x @ y.T - time_component(x, c) @ time_component(y, c).T    
                                        # <x,y>_L = <x_s,y_s> − x_t y_t
    d_L = torch.acosh((-c * inner).clamp_min(1 + EPS)) / c.sqrt()     
                                        # d_L = arcosh(−c<x,y>_L) / sqrt(c)
    return d_L


def euclidean_distance(x, y):
    """Euclidean distance between every row of x and every row of y"""
    d2 = (x ** 2).sum(-1, keepdim=True) + (y ** 2).sum(-1) - 2 * x @ y.T    
                                        # ||x−y||^2 = ||x||² + ||y||² − 2<x,y>
    return d2.clamp_min(EPS).sqrt()


def embed(u, geometry, alpha, c):
    """Final embedding z from an encoder output u"""
    if geometry == "sphere":
        return F.normalize(u, dim=-1)   # z = u / ||u||
    v = alpha * u                       # v = alpha * u
    
    if geometry == "euclidean":
        return v                        # z = v
    else:
        return exp_map0(v, c)           # z = expm_0(v)
    

def similarity(zi, zt, geometry, c):
    """kappa between every image (rows) and every text (columns)"""
    if geometry == "sphere":
        return zi @ zt.T                # kappa = <z_i, z_t>
    if geometry == "euclidean":
        return -euclidean_distance(zi, zt)                         
                                        # kappa = −||z_i − z_t||
    else:
        return -lorentz_distance(zi, zt, c) 
                                        # kappa = −d_L(z_i, z_t)
                                        
                                        
def origin_distance(z, geometry, c):
    """Distance to the origin, for logging purposes"""
    if geometry == "lorentz":
        return torch.asinh(c.sqrt() * z.norm(dim=-1)) / c.sqrt()   
                                        # d_L(0, x) = asinh(sqrt(c)||x_s||) / sqrt(c) = ||v||
    return z.norm(dim=-1)               # E: ‖z‖,  sphere is always 1