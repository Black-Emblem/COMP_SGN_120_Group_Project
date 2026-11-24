import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from mlcroissant import Dataset
import librosa
import torch
from pandas.core import sample
from torch import nn
import torch.multiprocessing
from torchvision import datasets, transforms
from torch.utils.tensorboard import SummaryWriter
from torchsummary import summary
import torchvision
from tqdm.auto import tqdm
from timeit import default_timer as timer


def load_wav_files(): # loads .wav file and classifies them based on their name
    # expected file structure:  #car#internalCombastion#recording_num#further_information.wav
    vehicle_types = [ # Vehicle classes [ Class, [ Subclasses ]]
        ["Car", ["Internal combustion", "Electric vehicle", "Other"]],
        ["Truck", ["Normal", "Vans", "Other"]],
        ["Bus", ["Normal", "Other"]],
        #["Motorcycle", ["Scouter", "Sports-bike", "Chopper", "other"]],
        ["Motorcycle", ["Normal", "Other"]],
        ["Train", ["Overground", "Tram", "Metro", "Other"]],
        #["Airplane", ["TurboJet/TurboFan", "TurboProp"]],
        ["Airplane", ["Normal", "Other"]],
        ["Helicopter", ["Normal", "Other"]],
        ["Boat", ["Normal", "Other"]],
    ]
    pass

def categorizeDownloadedFiles(): # renames and organises files downloaded from freesound.com to fit into this program.
    pass

def checkAudioDuration(): #Checks the audio duration to see if it fits into the specified 5-6 second limit.
    #if audio_d > 8s -> discards
    # if audio_d > 6s -> trims
    # passes audio < 6 && > 5
    # if audio_d < 5s -> pads
    # if audio_d < 3.5s -> discards
    pass

def trimSample(): # returns trimmed audio
    # locates middle of the recording and trims anything over 3s fom the middle point
    pass

def padSample():  # returns padded audio
    # locates middle of the recording and pads with zeros to create a 5s file
    pass

def load_vehicle_sounds_classification_dataset_dataset():
    pass

def load_final_vehicle_sounds_dataset():
    pass

