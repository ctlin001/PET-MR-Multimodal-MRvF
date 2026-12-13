%function [Model] = ModelPar()

%% This file contains the parameters of the simulation

%% Global flags
Model.Flag.Verbose      =   0;          % 1: Display verbal informations
Model.Flag.Display      =   0;          % 1: Display illustrations
Model.Flag.SaveGeo      =   0;          % 1: Save/Load geometry
Model.Flag.ExtGeometry  =   0;          % 0: create/load internal geometry 1: Load external geometry (ex: from microscopy).
Model.Flag.SingleCast   =   1;          % 1: Cast to single to speed up FFT computation
Model.Flag.B0Ori3D      =   1;          % 1: Mag field is averaged over 3 orthogonal direction, 0: B0 is in plane
Model.Flag.OffFlipAng   =   0;          % 1: Account for flip angle inhomogneity due to B0 variation
Model.Flag.DynCA        =   0;          % 1: Contrast agent is injected during simulations.(read model.phy.CA and model.AIF)
Model.Flag.RoundGrad    =   0;          % 0: Input grad values (also in SeqPar) are in T/m. 1: Input grad values are integers and produce n2Pi dephasing over voxel
Model.Flag.ExtraVascOnly=   0;          % 1: Measure only extravascular component
Model.Flag.HinderedDiff =   1;          % 1: Vessels are impermeable to proton diffusion
Model.Flag.MCDiffusion  =   0;          % 0: Determinsitic diffusion approach. 1: Monte Carlo approach
Model.Flag.ScaleSpaceKer=   1;          % 1: Switch diffusion kernel to ScaleSpace one (solve discrete diffusion equation for determinsitic diffusion approach)
Model.Flag.CastFact     =   1;          % Measured volume fraction of the voxel. (Def=0.85) helps with accuracy when D>O and deterministic approach

%% Table
Model.Table.Type        =   'QuasiRand';     % Type of table created ('Regular', 'Rand' or 'QuasiRand')
                                             % NB : If you use a non regular table you should only specify [Min Max] for the variable
Model.Table.NbSignals   =   1500000;            % Don't forget to put varying parameters!

%% Main parameters 
Model.phy.B0            =   3;              % Static Magnetic Field (T)
Model.phy.DH2O          =   1000*1e-12;        % Proton diffusion (m2/s) (Def=1000*1e-12)
Model.phy.gamma         =   2.675*1e8;      % Gyromategnic ratio (rad/T/s)
Model.NbOfSpins         =   500;           % Number of spins used if Monte Carlo Approach (Def>500)
Model.dt                =   0.5*1e-3;       % Time resolution (s) (Def=0.5e-3)

%% Geometry
%(if Flag.extGeometry=1)
Model.geo.extvascpath   =   '/';         % Path to geometry
Model.geo.extvascname   =   '/';         % Name with file extension (.mat, .tif, .jpg)
Model.geo.extvascfov    =   250*1e-6;    % Field of view (m)

%(if Flag.extGeometry=0)
Model.geo.fov           =   1563*1e-6;   % (m) Voxel desired fov 
Model.geo.res           =   128;         % Dimension of the lattice (Def=256)
Model.geo.path          =   '/tmp';      % Path where geometry is save/load

Model.geo.vasc.Id       =   0;           % Id # of vascular geometry used as random seed, 0 will be overwritten by a random value before passing to VoxelSim2D
Model.geo.vasc.Vf       =   [0.0025 0.15];        % Blood volume fraction (%) (Def=0.025)
Model.geo.vasc.R        =   [2*1e-6 25*1e-6];      % Radius of the vessels (m) (Def=5*1e-6)
Model.geo.vasc.VarCoeff =   0;           % Variation coefficient for R (frac) (StdDev = VarCoeff*R)
Model.geo.vasc.Inter    =   1*1e-6;      % (m) Interspace between vessels (-1 generates a cartesian grid if number of vessel is squared) (Def=1e-6)

Model.geo.cell.Id       =   0;           % Id # of the cell geometry (linked to vascular geometry index)
Model.geo.cell.Rc       =   15*1e-6;     % Maximum Radius of the cells (m) (Def=15*1e-6) 
Model.geo.cell.Inter    =   0.2*1e-6;    % Interspace between cells and cell-vessel (m) (Def=0.2*1e-6)
Model.geo.cell.Poro     =   1;           % Fraction of the ees: (ees volume) / (total volume)

%% Physic/Physio param
Model.phy.M0.vasc       =   1;                  % Proton concentration in blood vessels
Model.phy.M0.cell       =   1;                  % Proton concentration in cells
Model.phy.M0.ees        =   1;                  % Proton concentration in extravasc extracell

Model.phy.vasc.Hct      =   0.42;               % Blood Hematocrit (Frac) (Def=0.42)
Model.phy.vasc.SO2      =   [0.3 0.95];              % Blood Oxygen Saturation (Frac) (Def=0.7) -- khi will be calculated in VoxelSim2D_do_one
Model.phy.vasc.T1       =   1500*1e-3;          % Blood longitudinal relaxation (s) Can be Inf
Model.phy.vasc.T2       =   [50*1e-3 200*1e-3];           % Blood transverse relaxation(s) Can be Inf
Model.phy.khiPlasma     =   4*pi*(-0.722e-6);   % magnetic susceptibility of blood plasma, SI units
Model.phy.khiOxyRbc     =   4*pi*(-0.736e-6);   % magnetic susceptibility of red blood cells with fully oxygenated hemoglobin, SI units
Model.phy.dKhiDORbc     =   4*pi*  0.264e-6;    % difference in magn. susc. between fully deoxygenated and oxygenated RBCs, SI units
Model.phy.vasc.KhiUSPIO =   4*pi*0*1e-6;      % Magnetic susceptibility of USPIO at equilibrium (MKS) (Def=3.5*1e-6 at 4.7T - 1.75e-6 at 9.4T)
% Model.phy.vasc.khi      =   Model.phy.vasc.Hct*(Model.phy.khiOxyRbc + (1-Model.phy.vasc.SO2)*Model.phy.dKhiDORbc) + (1-Model.phy.vasc.Hct)*Model.phy.khiPlasma;% Compute vascular khi
% Model.phy.vasc.khi      =   Model.phy.vasc.khi + Model.phy.vasc.KhiUSPIO;% Update vascular khi with khiUSPIO

Model.phy.cell.khi      =   Model.phy.vasc.Hct*Model.phy.khiOxyRbc+(1-Model.phy.vasc.Hct)*Model.phy.khiPlasma;    % Magnetic susceptibility in cells (Def corresponds to 100% oxy blood) (MKS)
Model.phy.cell.T1       =   1500*1e-3;        	% Cell longitudinal relaxation (s) Can be Inf
Model.phy.cell.T2       =   100*1e-3;        	% Cell transverse relaxation (s) Can be Inf

Model.phy.ees.khi       =   Model.phy.vasc.Hct*Model.phy.khiOxyRbc+(1-Model.phy.vasc.Hct)*Model.phy.khiPlasma;    % Magnetic susceptibility in ees (Def corresponds to 100% oxy blood) (MKS)
Model.phy.ees.T1        =   1500*1e-3;       	% ees longitudinal relaxation (s) Can be Inf
Model.phy.ees.T2        =   100*1e-3;          	% ees transverse relaxation (s) Can be Inf

%% Contrast agent bolus
%(if Flag.DynCA=1)
Model.phy.CA.r1         =   3.3;           % T1 relaxivity rate of CA(/mM/s-1) (Def=3.3)
Model.phy.CA.r2         =   4.1;           % T2 relaxivity rate of CA(/mM/s-1) (Def=4.1)
Model.phy.CA.D          =   100*1e-11;     % Diffusivity of CA (m2/s) (Def=>  D0 =4.6*1e-11, Dfree = 48.5*1e-11) 
Model.phy.CA.k          =   30*1e-3;       % Permeability of the vessel wall to CA (/s) (Def=4.8*1e-3)
Model.phy.CA.khi_mol    =   2.7*1e-8*4*pi; % Mag Susceptibility of the CA(/mM) (Def=2.7*1e-8*4*pi)

Model.AIF.mode          =   'fast';      % mode 'step', 'slow', 'fast' (1st pass type), 'mix' (1st pass + slow), 'dirac', 'ladder'
Model.AIF.Ta            =   0.03;        % Arrival time (s). Might be an array in 'ladder' mode def=0
Model.AIF.Cpic          =   2.7;         % Peak concentration (mM). Might be an array in 'ladder' mode
Model.AIF.F             =   100;         % Fraction of the voxel renewed (/s) (Def=0.01?)

%% Magnetic fields
Model.vox.B0theta       =   pi/2;      % orientation of B0. If Model.Flag.B0Ori3D is 1, this parameter is unused.
Model.vox.B0phi         =   0;         % orientation of B0.
Model.vox.RFfact        =   1;         % Factor applied on the angle of the RF pulse (B1 sensitivity)
Model.vox.B0off         =   0;         % B0 offset (Hz)
Model.vox.B0Gr.gx       =   0;         % Additional gradient within the voxel x component  (T/m or n2Pi depending on RoundGradFlag)
Model.vox.B0Gr.gx2      =   0;         % Additional gradient within the voxel x2 component (T/m or n2Pi depending on RoundGradFlag)          
Model.vox.B0Gr.gy       =   0;         % Additional gradient within the voxel y component  (T/m or n2Pi depending on RoundGradFlag)
Model.vox.B0Gr.gy2      =   0;         % Additional gradient within the voxel y2 component (T/m or n2Pi depending on RoundGradFlag)

