import torch 


###############################################################################
# Constants & Configuration
###############################################################################

CUTOFF = 7.6
BOX_SIZE = 12.4155
NAME = 'EGNN_15_DIM_CYCLE'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

