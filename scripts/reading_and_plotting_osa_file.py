
'''
@author:     Zhengguang Zhao at the University of Emergency Management
@copyright:  Copyright 2016-2026, Zhengguang Zhao
@license:    GNU LESSER GENERAL PUBLIC LICENSE Version 2.1
@contact:    zg.zhao@outlook.com

A script for reading and plotting distributed acoustic sensing (DAS) data in the format of OSA.
A .osa file is created by the software Optix developed by OptaSoft. 
'''

import sys 
sys.path.append(".") 

from dxs.das.dastables import DasDataset



def main():


    # Example usage of the DasDataset class
    args = {'das_format': 'OSA by OptaSoft',  
            'data_type': 'Raw', # raw or accumulated phase change
            'value_type': 'Amplitude',
            'time_delta': 0.0, # unit is second
            'length_delta': 0.0, # unit is second
            
            'das_channel_clip': 'Off',
            'das_channel_mode': 'Channel',
            'das_channel_min': 0.,
            'das_channel_max': 1000.,
            'das_sample_clip': 'Off',
            'das_sample_mode': 'Sample',
            'das_sample_min': 0.,
            'das_sample_max': 1000.,
            }
    # Load a DAS dataset from an OSA file
    filepath = r'F:\Github\OptixUtils\data\das_for_diverter_raw.osa'
    dasdataset = DasDataset.fromOSA(filepath, data_type='Raw', args=args)
    
    # Define plotting arguments
    plotArgs = {
                'das_channel_clip': 'Off',
                'das_channel_mode': 'Channel',
                'das_channel_min': 0.,
                'das_channel_max': 1000.,
                'das_sample_clip': 'Off',
                'das_sample_mode': 'Sample',
                'das_sample_min': 0.,
                'das_sample_max': 1000.,         
                'plot_mode': 'Waterfall 2D',
                'cmap': 'jet',
                'plot_type': 'imshow', 
                'interpolation': 'nearest',
                'cbar_label': 'Energy',
                'vmin': 0.0,
                'vmax': 1.0,
                'xlabel': 'Datetime',
                'ylabel': 'Depth (m)',
                'value_unit': 'Unknown',
                'markersize': 10.,
                'linewidth': 1.0,
                'y_major_locator_base': 20.0,
                'y_minor_locator_base': 5.0,
                'locus_mode': 'Length',
            }
    
    # Generate the waterfall plot
    dasdataset.plotWaterfall2D(plotArgs)
    
    print('Reading and plotting completed.')


# %%
if __name__ == '__main__':
    
    main()