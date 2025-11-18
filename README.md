# MSOR-CRNN for MRI Reconstruction  
**Multi-Scale Feature Propagation and Online Re-parameterization Enhanced Convolutional Recurrent Neural Network**

---

## General

**Goal**  
Improve MRI reconstruction quality while maintaining the efficiency of the CRNN structure.

**Core Ideas**  
- Online re-parameterization fuses multi-branch paths into a single original pipeline.  
- Multi-scale feature extraction inside each layer (conceptually similar to ASPP but simpler).  

**Performance**  
- Improved reconstruction image quality.  
- ~30 fps reconstruction speed in a 208×208 FOV scenario.

---

## Data

### Clinical CMR Dataset  
Replication from:  
El-Rewaidy, Hossam. 2020. *Replication Data for: Multi-Domain Convolutional Neural Network (MD-CNN) For Radial Reconstruction of Dynamic Cardiac MRI.* Harvard Dataverse.  
https://doi.org/10.7910/DVN/CI3WB6

Processing notes:  
- Only the **196-spoke** sequences were used.  
- Delay calculated with **BART**.  
- **SCC** used to compress coils to **8** channels.

---

### Phantom Intervention Dataset  
- Dynamic phantoms scanned using continuous sampling.  
- Tiny golden angle radial trajectory with **scale = 13**.  
- Contains 7 vessel phantoms.

---

## Main References

- Qin, C., Schlemper, J., Caballero, J., Price, A. N., Hajnal, J. V., & Rueckert, D. (2018).  
  *Convolutional recurrent neural networks for dynamic MR image reconstruction.*  
  IEEE Transactions on Medical Imaging, 38(1), 280–290.

- Hu, M., Feng, J., Hua, J., Lai, B., Huang, J., Gong, X., & Hua, X. S. (2022).  
  *Online Convolutional Re-parameterization.*  
  CVPR 2022, pp. 568–577.

- Ma, W., Wu, Y., Cen, F., & Wang, G. (2020).  
  *MDFN: Multi-scale deep feature learning network for object detection.*  
  Pattern Recognition, 100, 107149.

---
