"""TP7 : tests des pertes sur CPU (exercice 1 étape 2 et exercice 4 étape 1)."""
import math

import torch

from losses import ArcFaceHead, batch_hard_triplet, nt_xent

print("=== NT-Xent (exercice 1) ===")
torch.manual_seed(0)
z = torch.randn(256, 128)
print("deux vues identiques   :", nt_xent(z, z).item())
print("vues indépendantes     :", nt_xent(z, torch.randn(256, 128)).item())
print("toutes égales          :", nt_xent(torch.ones(256, 128), torch.ones(256, 128)).item(),
      "| log(2N-1) =", math.log(511))

print("\n=== Triplet et ArcFace (exercice 4) ===")
torch.manual_seed(0)
y = torch.arange(4).repeat_interleave(4)                 # P = 4 classes × K = 4
emb = torch.randn(16, 128, requires_grad=True)
loss, active = batch_hard_triplet(emb, y)
loss.backward()
print("triplet aléatoire :", loss.item(), "ancres actives :", active.item())
sep = torch.eye(128)[y * 10]                             # chaque classe sur son propre axe
print("triplet classes séparées :", batch_hard_triplet(sep, y)[0].item())
head = ArcFaceHead(128, 4)
emb.grad = None
loss_arc = head(emb, y)
loss_arc.backward()
print("ArcFace :", loss_arc.item(), "| gradient fini :", torch.isfinite(emb.grad).all().item())
