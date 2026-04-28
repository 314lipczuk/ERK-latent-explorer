# -*- coding: utf-8 -*-
"""
Created on Thu Apr  2 11:29:15 2026

@author: lott
"""

import matplotlib.pyplot as plt

import numpy as np
import math

def EGFR_CASCADE_Model(X, Input, EGFRt):
    EGFRp, RGa, EGFEGFRp, EGFEGFR, N2a, Ras_a, Raf_a, MEK_a, ERK_a, NFB_a, dusp, DUSP, AKTa= X
    
    EGF = Input
    
    k_on=0.003; k_off=0.01668
    if(Input==1):
        EGF = 1.2#(k_off*0.15)/(k_on*0.85)
    
    #########################################################
    K_1R=0.5/60; K_D1=0.5/60; Ptase=1
    K_6R=40/60; K_6=1; K_D6=7.5/60; D_6=1; GAP=1
    K_5R=10/60; K_5=1; K_NFB=0.05; K_D5=3.75/60; D_5=1; Ptase_Raf=1
    K_4R=2/60; K_4=1; K_D4=0.5/60; D_4=1; Ptase_MEK=1
    K_2R=2/60; K_2=1; K_D2=0.25/60; D_2=0.1; 
    K_3F=0.0045/60; K_3=0.01; K_D3=0.0057/60; D_3=0.5; Ptase_NFB=1
    
    #DUSP=1
    dusp_basal=1; dusp_ind=6; K_dusp=0.1; T_dusp=90*60; T_DUSP=90*60
    
    Ras = 1 - Ras_a; Raf = 1 - Raf_a
    MEK = 1 - MEK_a; ERK = 1 - ERK_a; NFB = 1 - NFB_a
    ############################################################
    
    ############################################################
    kd = 5.56
    alph1 = 0.001; alph2 = 0.3;  alph3 = 0.7
    Gamma1 = 1.9;  Gamma2 = 0.1;
    epsilon = 0.01
    
    k1 = 0.5; k2 = 0.5; k5 = 1.613
    b1 = 11; b2 = 1.1
    K_7 = 1; K_7R = 0.01; K_8 = 1; K_8R = 0.05
    K_9 = 0.01; K_10 = 0.05
    

    kon = 0.001; koff = kd*kon
    RGt = 1; N2t = 1; AKTt = 1

    RGi = RGt - RGa
    N2i = N2t - N2a
    AKTi = AKTt - AKTa
        
    EGFR = EGFRt - (EGFRp + EGFEGFR + EGFEGFRp)
    
    #############################################################

    
    dEGFRp = EGFR*(alph1*EGFR + alph2*EGFRp + alph3*EGFEGFRp + K_7R*AKTa*EGFR/(K_7 + EGFR) ) - EGFRp*(Gamma1*RGa + Gamma2*N2a) \
             - kon*2*(EGFRp**2)*EGF + koff*EGFEGFRp #+ np.random.normal(0, 0.001)
    
    dRGa = k1*RGi - k2*RGa - b1*RGa*(EGFRp + 2*EGFEGFRp) #+ np.random.normal(0, 0.001)

    dEGFEGFRp = k5*EGFEGFR - Gamma1*RGa*EGFEGFRp - Gamma2*N2a*EGFEGFRp + kon*(EGFRp**2 + EGFR**2)*EGF \
                - koff*EGFEGFRp #+ np.random.normal(0, 0.001)

    dEGFEGFR = -k5*EGFEGFR + Gamma1*RGa*EGFEGFRp + Gamma2*N2a*EGFEGFRp - koff*EGFEGFR #+ np.random.normal(0, 0.001)
    
    dN2a = epsilon*(k1*N2i - k2*N2a + b2*(EGFRp + 2*EGFEGFRp)*N2i) + np.random.normal(0, 0.01)

    #dEGFR = -EGFR*(alph1*EGFR + alph2*EGFRp + alph3*EGFEGFRp + K_7R*EGFR*AKTa/(K_7 + EGFR) ) + EGFRp*(Gamma1*RGa + Gamma2*N2a) \
     #       - kon*2*(EGFR**2)*EGF + koff*EGFEGFRp + koff*2*EGFEGFR  
          
    dRas_a = K_6R*(EGFRp + EGFEGFRp)*Ras/(K_6 + Ras) - K_D6*GAP*Ras_a/(D_6 + Ras_a) + np.random.normal(0, 0.005)
    dRaf_a = K_5R*Ras_a*(Raf/(K_5 + Raf))*(K_NFB**2/(K_NFB**2 + NFB_a**2)) - K_D5*Ptase_Raf*Raf_a/(D_5 + Raf_a) + np.random.normal(0, 0.005)
        
    dMEK_a = K_4R*Raf_a*MEK/(K_4 + MEK) - K_D4*Ptase_MEK*MEK_a/(D_4 + MEK_a) #+ np.random.normal(0, 0.005)
    dERK_a = K_2R*MEK_a*ERK/(K_2 + ERK) - K_D2*DUSP*ERK_a/(D_2 + ERK_a) #+ np.random.normal(0, 0.005)
    dNFB_a = K_3F*ERK_a*NFB/(K_3 + NFB) - K_D3*Ptase_NFB*NFB_a/(D_3 + NFB_a) #+ np.random.normal(0, 0.005)
    ddusp = dusp_basal*(1 + dusp_ind*(ERK_a**2/(K_dusp + ERK_a**2)))*math.log(2)/T_dusp - dusp*math.log(2)/T_dusp
    dDUSP = (dusp - DUSP)*math.log(2)/T_DUSP
    dAKTa = K_9*AKTi - K_10*AKTa + K_8R*(EGFRp + EGFEGFRp)*AKTi/(K_8 + AKTi) + np.random.normal(0, 0.005)
    
    dXdt = np.array([dEGFRp,    # A
                     dRGa,      # B
                     dEGFEGFRp, # C
                     dEGFEGFR,  # D
                     dN2a,      # E
                     dRas_a,    # F
                     dRaf_a,    # G
                     dMEK_a,    # H
                     dERK_a,    # I
                     dNFB_a,    # J
                     ddusp,     # K
                     dDUSP,     # L
                     dAKTa])    # M

    return dXdt

def Degrade_position(InArray):
    Dec_points = []
    for i in range(InArray.shape[0]-1):
        if(InArray[i+1]>InArray[i]):
            Dec_points.append(i)
    return np.asarray(Dec_points)

#%% Integrator
def integrator(X0, Input, h, Pts, Par_EGFRt, Degrade_pos):
    Y = np.zeros([len(X0), Pts])
    Y[:,0] = X0
    for i in range(Pts-1):
        if(np.isin(i, Degrade_pos) == True):
            Par_EGFRt = Tanh_fun(Par_EGFRt)
        
        dY = EGFR_CASCADE_Model(Y[:,i], Input[i], Par_EGFRt)
        Y[:,i+1] = Y[:,i] + h*dY
    # return Y
    return tuple([y for y in Y]) # left for compatibility with previous integrator

def Tanh_fun(xval):
    a=1.136; b=2.53; c=60; d=0.4
    return ( (2/(b + np.exp(-c*(xval -a) )) ) + d)   

#%% Stimulus generation

def Pulse_pos_array(Pulse_start, Pulse_length, blank, Repeat):
    """
    Generate array of pulse positions

    Parameters
    ----------
    Pulse_start : int
        Start of stimulus trains.
    Pulse_length : int
        Duration of stimulus presentation.
    blank : int
        Duration of inter pulse interval.
    Repeat : int
        Count of pulse repetitions.

    Returns
    -------
    pulse_posn_arr : list
        List of pulse start and end points in alternating order.
        pulse_posn_arr[0] -> Starting point of first pulse
        pulse_posn_arr[1] -> End point of first pulse
        pulse_posn_arr[2] -> Starting point of second pulse
        ...
    """
    pulse_posn_arr= []
    start=Pulse_start
    for i in range(Repeat):
        stop = start + Pulse_length
        pulse_posn_arr.append(start)
        pulse_posn_arr.append(stop)
        start+=(blank + Pulse_length)
    return pulse_posn_arr

def input_fun(t, spktime):
    """
    Generate input amplitude for a given timepoint.

    Parameters
    ----------
    t : int
        DESCRIPTION.
    spktime : list or ndarray-like
        List of stimulus on and offsets generated through Pulse_pos_array.

    Returns
    -------
    L_T : float
        Amplitude of input at given timepoint

    """
    kd=5.56
    k_on=0.003; k_off=0.01668
    L_T = (k_off*0.15)/(k_on*0.85)
    
    Flag=0
    for i in range(0, len(spktime), 2):
        if(t>=spktime[i] and t<=spktime[i+1]):
            Flag=1

    if(Flag==1):
        return(L_T)
    else:
        return(0)

#%% main
if __name__ == "__main__":
    xall = np.arange(0.8, 1.3, 0.01)

    # Quick verification plot for the tanh function
    fig, ax = plt.subplots(nrows=1,
                           ncols = 1,
                           figsize=(4,4),
                           dpi=300)
    ax.set_title("Tanh_fun")
    ax.plot(xall,
            Tanh_fun(xall))
    ax.set_xlabel('Input')
    ax.set_ylabel('Output')
    
    
    T = int(10800) # Total duration of timeseries
    h= 0.1 # timestep
    
    Pts = int(T/h)
    t = np.linspace(0,T,Pts)
    
    ### Generate the stimulus time series
    Pulse_start_bias=100; Pulse_len=3; Blank_len=[3, 10, 20, 60]; Pulse_Repeat=30
    
    # 3 minutes of pulse, 3 minutes of interval
    spklst = Pulse_pos_array(Pulse_start_bias,
                             Pulse_len*60, # multiply by 60 to scale from minutes
                             Blank_len[0]*60,
                             Pulse_Repeat)
    spklst = np.asarray(spklst)/h
    
    # 3 minutes of pulse, 10 minutes of interval
    spklst1 = Pulse_pos_array(Pulse_start_bias,
                              Pulse_len*60,
                              Blank_len[1]*60,
                              Pulse_Repeat)
    spklst1 = np.asarray(spklst1)/h
    
    # 3 minutes of pulse, 20 minutes of interval
    spklst2 = Pulse_pos_array(Pulse_start_bias,
                              Pulse_len*60,
                              Blank_len[2]*60,
                              Pulse_Repeat)
    spklst2 = np.asarray(spklst2)/h
    
    # 3 minutes of pulse, 60 minutes of interval
    spklst3 = Pulse_pos_array(Pulse_start_bias,
                              Pulse_len*60,
                              Blank_len[3]*60,
                              Pulse_Repeat)
    spklst3 = np.asarray(spklst3)/h
    
    Inp = np.zeros(Pts)
    for i in range(Pts):
        Inp[i] = input_fun(i, spklst)
    
    Inp1 = np.zeros(Pts)
    for i in range(Pts):
        Inp1[i] = input_fun(i, spklst1)
        
    Inp2 = np.zeros(Pts)
    for i in range(Pts):
        Inp2[i] = input_fun(i, spklst2)
    
    Inp3 = np.zeros(Pts)
    for i in range(Pts):
        Inp3[i] = input_fun(i, spklst3)
    
    # quick verification plot for the stimulus generation
    fig, axs = plt.subplots(nrows = 4,
                            ncols = 1,
                            figsize = (6,3),
                            dpi = 600,
                            sharex = True)
    fig.suptitle("Input timeseries")
    axs[0].plot(t/(60), Inp)
    axs[1].plot(t/(60), Inp1)
    axs[2].plot(t/(60), Inp2)
    axs[3].plot(t/(60), Inp3)
    axs[3].set_xlabel("Time (min.)")
    plt.show()
    
    #%% Set up and run integration
    inita=0; initc=0; initd=0;
    X0 = [inita, 0.3, initc, initd, 0.1, 0, 0, 0, 0, 0, 1, 1, 0.05]
    
    Par_EGFRt= 1.189
    
    
    Deg_Posns = Degrade_position(Inp)
    Deg_Posns1 = Degrade_position(Inp1)
    Deg_Posns2 = Degrade_position(Inp2)
    Deg_Posns3 = Degrade_position(Inp3)
    
    LeaveInitialSpks = 3    #Put Large No. for no degradation 
    
    An, Bn, Cn, Dn, En, Fn, Gn, Hn, In, Jn, Kn, Ln, Mn = integrator(X0, Inp, h, Pts, Par_EGFRt, Deg_Posns[LeaveInitialSpks:])
    An1, Bn1, Cn1, Dn1, En1, Fn1, Gn1, Hn1, In1, Jn1, Kn1, Ln1, Mn1 = integrator(X0, Inp1, h, Pts, Par_EGFRt, Deg_Posns1[LeaveInitialSpks:])
    An2, Bn2, Cn2, Dn2, En2, Fn2, Gn2, Hn2, In2, Jn2, Kn2, Ln2, Mn2 = integrator(X0, Inp2, h, Pts, Par_EGFRt, Deg_Posns2[LeaveInitialSpks:])
    An3, Bn3, Cn3, Dn3, En3, Fn3, Gn3, Hn3, In3, Jn3, Kn3, Ln3, Mn3 = integrator(X0, Inp3, h, Pts, Par_EGFRt, Deg_Posns3[LeaveInitialSpks:])
    
    #%% Timeseries figure
    Tn = np.arange(0, Pts)
    fig, ax = plt.subplots(nrows=1,
                           ncols=1,
                           dpi=300,
                           figsize=(6,3))
    fig.suptitle("Timeseries of 3'60'")
    ax.plot(Tn/(60*60/h), Inp3)
    ax.plot(Tn/(60*60/h), An3.T) # EGFRp
    ax.plot(Tn/(60*60/h), Cn3.T) # EGFEGFRp
    ax.plot(Tn/(60*60/h), In3.T) # ERK_a
    ax.set_xlabel("Time (hours)")
    plt.show()
    
    #%% State Space 3D
    
    # Get pre-stimulus points for normalization
    #    EGFRp      ;      MEK_a      ;      ERK_a
    An01 = An[::100]; Hn01 = Hn[::100]; In01 = In[::100]
    An11 = An1[::100]; Hn11 = Hn1[::100]; In11 = In1[::100]
    An21 = An2[::100]; Hn21 = Hn2[::100]; In21 = In2[::100]
    An31 = An3[::100]; Hn31 = Hn3[::100]; In31 = In3[::100]
    
    fig = plt.figure(figsize=(10,10), dpi=300)
    ax = plt.subplot(projection='3d')
    
    # Define maximal duration of depicted time series
    T_Max2= int(1080/3)  #divide by 1/2/3 for 3/2/1hr
    #T_Max2=450
    
    Inpn0 = Inp[::100] #3'3'
    Inpn1 = Inp1[::100] #3'10'
    Inpn2 = Inp2[::100] #3'20'
    Inpn3 = Inp3[::100] #3'60'
    
    for ti in range(0,T_Max2,1):
         #3'3'
         # thick line for when stimulus is present, thin line otherwise
        if(Inpn0[ti]>0):
            ax.plot(Hn01[ti:ti+2],An01[ti:ti+2], In01[ti:ti+2], color='C1', lw=8)
        else:
            ax.plot(Hn01[ti:ti+2],An01[ti:ti+2], In01[ti:ti+2], color='C1', lw=3, alpha=0.4)
    
        #3'60'
        if(Inpn3[ti]>0):
            ax.plot(Hn31[ti: ti+2], An31[ti: ti+2], In31[ti: ti+2], color='darkblue', lw=7)
        else:
            ax.plot(Hn31[ti: ti+2], An31[ti: ti+2], In31[ti: ti+2], color='C0', lw=3, alpha=0.4)
            
    ax.set_xlabel('\n\nG', fontsize=25)
    ax.set_ylabel('\n\nF', fontsize=25)
    ax.set_zlabel('\n\nI', fontsize=25)
    
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    
    ax.view_init(elev=20, azim=150)
    plt.show()
