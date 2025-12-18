import numpy as np
# system parameters: reduced units
eps = 1.0                   # energy: amplitude epsilon (eps) from the Weeks-Chandler-Andersen potential
sgm = 1.0                   # length: particle diameter sigma (sgm)
m = 1.0                     # mass: particle mass m
BOX_L = [20.0, 20.0, 20.0]      # box length
N_MONOMEROS = 2
conversion_factor = 6.02214/10 # If the density is in molar, multiplication by this factor gives density in number of particles per nm^3
sigma = 0.355               # sigma in nm for molar units

# time: derived quantity
density = 0.00005

#box_l = np.power(1480/density,1/3)                 # box size
dt = 0.01                   # time step
skin = 0.4                  # skin of Verlet list
pKa = 4.0



PART_TYPE = {'monomero' : 0}

# Langevin thermostat parameters
kBT = 1.0                       # temperature
LANGEVIN_PARAMS = {'kT': kBT,
                   'gamma': 1.0,    # gamma thermostat
                   'seed': int(10**6*np.random.random())}      # seed
                   
# Non-bonded interactions
# in WCA pot: cutoff=2^(1/6)*sigma and  shift="auto"
NONBOND_WCA_PARAMS = {'epsilon' :eps,
                      'sigma' : sgm}

# Steepest decendent parameters
STEEPEST_DESCENT_PARAMS = {'f_tol': 1e-2,
                           'e_tol': 1e-5,
                           'damping': 30,
                           'max_steps': 10000,
                           'max_displacement': 0.01,
                           'emstep': 10}


# Warmup integration
warm_steps = int(1.0/dt)
warm_n_times = 40000
warmup_loop = 1                     # number of warmup function iteractions (= calls)
warmup_counter = 0                  # counter of warmup function calls
energies_tot_warm_bool = True       # calculation of warmup energy

# Integration
int_steps = int(1.0/dt)     # integration steps (chosen such that after int_steps, one unit of time is achieved)
int_n_times = 50         # number of iterations within correlated configurations
int_uncorr_times = 25       # number of iterations for uncorrelated configurations

TUNE_SET = {'tune_bool' : True,
             'i_val_1' : 15000,
             'i_val_2' : 80000}
             
TUNE_SKIN_PARAM = {'min_skin' : 0.1, 
                   'max_skin': 1.0, 
                   'tol' : 0.05, 
                   'int_steps' : 50*int_steps, 
                   'adjust_max_skin' : True}


# Checkpointing
CHECK_NAME = "chk-res"
CHECKPOINT_PERIOD = 50
