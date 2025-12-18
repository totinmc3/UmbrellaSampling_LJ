import logging
import sys
import argparse
import os

# Operaciones matemáticas
import numpy as np
import scipy.optimize

# EspressoMD
import espressomd
import espressomd.analyze
import espressomd.accumulators
import espressomd.observables
import espressomd.polymer
import espressomd.io.writer.vtf

# Módulos propios
import handling.handler as handler
import parameters_bias

espressomd.assert_features(['LENNARD_JONES'])
logging.basicConfig(level=logging.INFO, stream=sys.stdout)

############################################################ FUNCIONES

def interacciones_LJ(system, TYPE_MONOMERO, LJ_EPSILON, LJ_SIGMA, LJ_CUTOFF):
    """
    
    Configura las interacciones Lennard-Jones entre monómeros.

    params
    ------
    system : espressomd.System
        El sistema de simulación.
    TYPE_MONOMERO : int
        El tipo de partícula para los monómeros.
    LJ_EPSILON : float
        Parámetro epsilon de Lennard-Jones.
    LJ_SIGMA : float
        Parámetro sigma de Lennard-Jones.
    LJ_CUTOFF : float
        Distancia de corte para la interacción Lennard-Jones.
    
    
    """
    system.non_bonded_inter[TYPE_MONOMERO, TYPE_MONOMERO].lennard_jones.set_params(
        epsilon=LJ_EPSILON, sigma=LJ_SIGMA, shift="auto", cutoff=LJ_CUTOFF
    )





def aplicar_bias(system, TYPE_MONOMERO, val_k, val_r0):
    """
    Crea un NUEVO bond armónico y lo aplica a los monómeros.
    Primero elimina cualquier bond previo para evitar acumulaciones y errores de read-only.

    params
    ------
    """

    # Bond armonico definido con espressomd
    hb_new = espressomd.interactions.HarmonicBond(k=val_k, r_0=val_r0)

    system.bonded_inter.add(hb_new)

    #nombrar pokemones

    p1=system.part.by_id(0)
    p2=system.part.by_id(1)

    p1.add_bond((hb_new, p2))

    return hb_new



def eliminar_bias(system):
    """
    Elimina los bonds de las partículas y luego del sistema global.
    """
    # 1. Eliminar el bond de la partícula que lo "posee" (en tu caso p1 tiene el bond hacia p2)
    p1 = system.part.by_id(0)
    p1.delete_all_bonds() 
    
    # 2. Ahora es seguro limpiar el registro global
    system.bonded_inter.clear()
def colocar_monomeros(system, TYPE_MONOMERO, N_MONOMEROS):
    system.part.add(
        type=[TYPE_MONOMERO] * N_MONOMEROS,
        pos=np.random.random((N_MONOMEROS, 3)) * system.box_l
    )

############################################################ PARÁMETROS


# Importados
N = parameters_bias.N_MONOMEROS
BOX_L = parameters_bias.BOX_L
TIME_STEP = parameters_bias.dt 
SKIN = parameters_bias.skin
TYPE_MONOMERO = parameters_bias.PART_TYPE['monomero'] 
LJ_EPSILON = parameters_bias.eps 
LJ_SIGMA = parameters_bias.sgm 
LJ_CUTOFF = parameters_bias.sgm * np.power(2, 1/6)
MASS = parameters_bias.m 
GAMMA = parameters_bias.LANGEVIN_PARAMS['gamma'] 
kT = parameters_bias.LANGEVIN_PARAMS['kT'] 

############################################################ CREAR SISTEMA

system = espressomd.System(box_l=np.array(BOX_L))
system.time_step = TIME_STEP
system.cell_system.skin = SKIN

logging.info(f"N_MONOMEROS = {N}")

# 1. Configurar LJ y Monómeros
colocar_monomeros(system, TYPE_MONOMERO, N)

p1=system.part.by_id(0)
p2=system.part.by_id(1)

interacciones_LJ(system, TYPE_MONOMERO, LJ_EPSILON, LJ_SIGMA, LJ_CUTOFF)
# aplicar_bias(system, TYPE_MONOMERO, val_k=1.0, val_r0=5.0)  # Valor inicial cualquiera


logging.info("Minimizando energía (Steepest Descent)...")
system.thermostat.turn_off() 


# handler.remove_overlap(system, parameters_bias.STEEPEST_DESCENT_PARAMS)


logging.info("Iniciando dinámica (Langevin thermostat)...")
system.thermostat.set_langevin(kT=kT, gamma=GAMMA, seed=42)

############################################################ SIMULACIÓN

tune_params = parameters_bias.TUNE_SET.copy()
tune_params['tune_bool'] = False 

output_file = "umbrella_output.dat"
logging.info(f"Iniciando muestreo. Escribiendo en {output_file}")
output_root = "resultados_umbrella"






linespace = np.linspace(0.1, 4, 200)
R_0_vals = linespace  # Valores de R_0 a explorar

K_list = [100]  # Constantes de resorte a explorar


     
for i, k_target in enumerate(K_list):
    
    k_folder_name = f"K={k_target}"
    current_k_dir = os.path.join(output_root, k_folder_name)
    os.makedirs(current_k_dir, exist_ok=True)
    
    print(f"\n=== Iniciando bloque para K = {k_target} ===")
    print(f"    Directorio de salida: {current_k_dir}")

    
    
    for j in range(len(R_0_vals)):
        eliminar_bias(system)
        r_0_target = R_0_vals[j]
        
        # Nombre del archivo de datos dentro de la carpeta K={val}
        filename = f"r0_{r_0_target:.4f}.dat"
        full_path = os.path.join(current_k_dir, filename)

        aplicar_bias(system, TYPE_MONOMERO, val_k=k_target, val_r0=r_0_target)
        print(f"   [K={k_target}] -> Calculando ventana r_0 = {r_0_target:.2f}")
        
        system.integrator.run(5000)  # Equilibración antes de muestrear

        distancias_acumuladas = []

        with open(full_path, "w") as fp:
            # Header informativo
            fp.write(f"# Muestreo Umbrella. K={k_target}, Target R0={r_0_target}\n")
            fp.write("# step \t r_0 \t dist_instantanea \t dist_promedio_acum \t k\n")

            for step in range(1000):

                system.integrator.run(100) 

                center_pos = system.part.by_id(1).pos
                pos_monomeros = system.part.select(type=TYPE_MONOMERO).pos # Selecciona TODAS las partículas


                dist_instantanea = system.distance(p1,p2)
                
                distancias_acumuladas.append(dist_instantanea)
                avg_dist_temporal = np.mean(distancias_acumuladas)
                
                fp.write(f"{step}\t {r_0_target:.4f}\t {dist_instantanea:.4f}\t {avg_dist_temporal:.4f}\t {k_target}\n")
                
                fp.flush()
                
            print(f"      -> Fin ventana. <Dist> final = {avg_dist_temporal:.4f}")
        
print("\n--- Umbrella Sampling Completo Finalizado ---")













logging.info("Terminado.")