import torch
from torch import nn
import streamlit as st
import matplotlib.pyplot as plt


net = nn.Sequential(
    nn.Linear(6, 64),
    nn.ReLU(),
    nn.Linear(64, 128),
    nn.ReLU(),
    nn.Linear(128, 100)
)


def load_net():
    checkpoint = torch.load("../checkpoints/vol_generator.pt", map_location="cpu")

    net.load_state_dict(checkpoint["state_dict"])
    net.eval()

    return net