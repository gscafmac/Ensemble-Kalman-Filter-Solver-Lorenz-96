import functions.lorenz_new as o
import numpy as np
import matplotlib.pyplot as plt

def run_main():
    N = 40
    dt = 0.01
    final_time = 30
    forcing_values = [4, 6, 8]

    for Fval in forcing_values:
        print(f"Running simulation for F = {Fval}")

        forcing = o.ConstantForcing(Fval)
        system = o.LorenzSystemEquations(N, forcing)

        x0 = system.random_initial()
        # x0_pert = x0 + np.random.normal(0,1e-6, N)
        x0_pert = x0 + 1e-12

        data1 = o.eulers_method_sys(system, dt, final_time, initial_state=x0)
        data2 = o.eulers_method_sys(system, dt, final_time, initial_state=x0_pert)

        diff = np.linalg.norm(data1 - data2, axis=0)
        t = np.arange(len(diff)) * dt
        
        plt.figure(figsize=(8, 5))
        plt.semilogy(t, diff)
        plt.xlabel("Time")
        plt.ylabel("difference")
        plt.title(f"Lyapunov Growth, N=40, F={Fval}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        
        lyap = o.estimate_lyapunov(diff, dt)
        print(f"Lyapunov exponent for F={Fval}:  {lyap:.4f}")

run_main()