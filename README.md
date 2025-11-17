# MSOR-CRNN
MSOR-CRNN for MRI reconstruction:  Multi-Scale Feature Propagation and Online Re-parameterization Enhanced Convolutional Recurrent Neural Network

# General
Goal        : to improve the reconstruction quality, while maintian the efficiency of CRNN structure
Core        : Online Re-parameterization fuses multi-branch path into the original pepiline; Multi-Scale in single layer similar to ASPP but still simple
Performance : improved image quality; ~30fps reconstruction speed in a 208*208 FOV case

# data
Clinical CMR data: 
    replicate from "El-Rewaidy, Hossam. 2020. “Replication Data for: Multi-Domain Convolutional Neural Network (MD-CNN) For Radial Reconstruction of Dynamic Cardiac MRI.” Harvard Dataverse. https://doi.org/10.7910/DVN/CI3WB6."
    only used the 196-spoke items; calculate delay with BART; SCC into 8 coil
Intervention data on phantoms:
    with continuous sampling with tiny golden angle radial trajectory with scale 13 on 7 vessel phantoms

# main refrence
Qin, C., Schlemper, J., Caballero, J., Price, A. N., Hajnal, J. V., & Rueckert, D. (2018). Convolutional recurrent neural networks for dynamic MR image reconstruction. IEEE transactions on medical imaging, 38(1), 280-290.
Hu, M., Feng, J., Hua, J., Lai, B., Huang, J., Gong, X., & Hua, X. S. (2022). Online convolutional re-parameterization. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition (pp. 568-577).
Ma, W., Wu, Y., Cen, F., & Wang, G. (2020). Mdfn: Multi-scale deep feature learning network for object detection. Pattern Recognition, 100, 107149.
