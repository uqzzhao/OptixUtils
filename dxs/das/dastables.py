'''
@author:     Zhengguang Zhao at the University of Emergency Management
@copyright:  Copyright 2016-2026, Zhengguang Zhao
@license:    GNU LESSER GENERAL PUBLIC LICENSE Version 2.1
@contact:    zg.zhao@outlook.com

DAS (Distributed Acoustic Sensing) Dataset Processing Library
This module provides classes and functions for processing DAS data files. 
This module also consists of helper functions for the software Optix developed by OptaSoft (www.opta-soft.com).
'''

import sys 
sys.path.append(".") 

import os 
import copy 
import numpy as np 
import pandas as pd 
import scipy.io as sio
from math import pi

import time 
import datetime
from dt_range import weekrange, timedeltarange

#
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
from mpl_toolkits.axes_grid1 import make_axes_locatable, axes_size

from matplotlib.dates import AutoDateLocator, DateFormatter 
from matplotlib.ticker import MultipleLocator, AutoMinorLocator
from matplotlib.font_manager import FontProperties 


from utils.utils import create_folder, transform_separator, decimal_to_string, list_files_with_suffix, load_dict,save_dict, round_half_up_two_decimals



class TimeStamps:
    """
    A class for generating timestamps based on start time, interval, unit, and count.

    Attributes:
        time_start (str): Starting time in format 'YYYY-MM-DD HH:MM:SS.fff' or 'YYYY-MM-DDTHH:MM:SS.fffZ'
        time_interval (float): Interval between timestamps
        time_unit (str): Unit of time ('s', 'ms', 'us')
        ntimes (int): Number of timestamps to generate
    """

    def __init__(self, time_start, time_interval, time_unit, ntimes):
        """
        Initializes the TimeStamps object.

        Args:
            time_start (str): Starting time in format 'YYYY-MM-DD HH:MM:SS.fff' or 'YYYY-MM-DDTHH:MM:SS.fffZ'
            time_interval (float): Interval between timestamps
            time_unit (str): Unit of time ('s', 'ms', 'us')
            ntimes (int): Number of timestamps to generate
        """
        # Store initialization parameters
        self.time_start = time_start
        self.time_interval = time_interval
        self.time_unit = time_unit
        self.ntimes = ntimes

        
    @property
    def timestamps(self):
        """
        Generates an array of timestamps based on the initial parameters.

        Returns:
            numpy.ndarray: Array of timestamps (Unix timestamps)
        """
        dts = []  # Initialize list to store timestamps

        # Check if time string is in ISO format with Z timezone indicator
        if self.time_start[-1].lower() == 'z':
            # Parse ISO format time string and adjust to local timezone (add 8 hours)
            dt_start_obj = datetime.datetime.strptime(self.time_start, '%Y-%m-%dT%H:%M:%S.%fZ') #"2022-06-12T12:00:00.00Z"
            dt_start_obj = dt_start_obj + datetime.timedelta(hours=8)
        
        else:
            # Parse standard datetime format
            dt_start_obj = datetime.datetime.strptime(self.time_start, '%Y-%m-%d %H:%M:%S.%f') #"2022-06-12 12:00:00.00"

        # Handle different time units
        if self.time_unit == 's':
            # Calculate end time based on number of intervals
            dt_end_obj = dt_start_obj + datetime.timedelta(seconds=self.time_interval * self.ntimes)

            # Generate timestamps at regular intervals
            for dt_obj in timedeltarange(dt_start_obj,dt_end_obj, datetime.timedelta(seconds=self.time_interval)):
                # Convert datetime object to Unix timestamp and append to list
                dt_stamp = datetime.datetime.timestamp(dt_obj)
                dts.append(dt_stamp)
        
        elif self.time_unit == 'ms':
            # Same process but for milliseconds
            dt_end_obj = dt_start_obj + datetime.timedelta(milliseconds=self.time_interval * self.ntimes)

            for dt_obj in timedeltarange(dt_start_obj,dt_end_obj, datetime.timedelta(milliseconds=self.time_interval)):
                dt_stamp = datetime.datetime.timestamp(dt_obj)
                dts.append(dt_stamp)

        elif self.time_unit == 'us':
            # Same process but for microseconds
            dt_end_obj = dt_start_obj + datetime.timedelta(microseconds=self.time_interval * self.ntimes)

            for dt_obj in timedeltarange(dt_start_obj,dt_end_obj, datetime.timedelta(microseconds=self.time_interval)):
                dt_stamp = datetime.datetime.timestamp(dt_obj)
                dts.append(dt_stamp)
        
        # Return all but the last timestamp (to match expected length)
        return np.array(dts[:-1])
    

    @property  
    def datetimes(self):
        """
        Generates an array of datetime objects based on the initial parameters.

        Returns:
            numpy.ndarray: Array of datetime objects
        """
        dts = []  # Initialize list to store datetime objects

        # Check if time string is in ISO format with Z timezone indicator
        if self.time_start[-1].lower() == 'z':
            # Parse ISO format time string and adjust to local timezone (add 8 hours)
            dt_start_obj = datetime.datetime.strptime(self.time_start, '%Y-%m-%dT%H:%M:%S.%fZ') #"2022-06-12T12:00:00.00Z"
            
            dt_start_obj = dt_start_obj + datetime.timedelta(hours=8)
        
        else:
            # Parse standard datetime format
            dt_start_obj = datetime.datetime.strptime(self.time_start, '%Y-%m-%d %H:%M:%S.%f') #"2022-06-12 12:00:00.00"

        # Handle different time units
        if self.time_unit == 's':
            # Calculate end time based on number of intervals
            dt_end_obj = dt_start_obj + datetime.timedelta(seconds=self.time_interval * self.ntimes)

            # Generate datetime objects at regular intervals
            for dt_obj in timedeltarange(dt_start_obj,dt_end_obj, datetime.timedelta(seconds=self.time_interval)):
                # Append datetime object directly to list
                dts.append(dt_obj)
        
        elif self.time_unit == 'ms':
            # Same process but for milliseconds
            dt_end_obj = dt_start_obj + datetime.timedelta(milliseconds=self.time_interval * self.ntimes)

            for dt_obj in timedeltarange(dt_start_obj,dt_end_obj, datetime.timedelta(milliseconds=self.time_interval)):
                # Append datetime object directly to list
                dts.append(dt_obj)

        elif self.time_unit == 'us':
            # Same process but for microseconds
            dt_end_obj = dt_start_obj + datetime.timedelta(microseconds=self.time_interval * self.ntimes)

            for dt_obj in timedeltarange(dt_start_obj,dt_end_obj, datetime.timedelta(microseconds=self.time_interval)):
                # Append datetime object directly to list
                dts.append(dt_obj)
        
        # Return all but the last datetime object (to match expected length)
        return np.array(dts[:-1])

 


class DasDataset:
    """
    A class for handling DAS (Distributed Acoustic Sensing) datasets.
    
    The dataDict dictionary contains the following keys:
    - version (str): Format version (default: '2.0')
    - data_type (str): Type of DAS data ('DAS-DTGS', 'DAS-FBE', 'DAS-FFT', 'DAS-LFDAS', default: 'DAS')
    - format (str): Data format description (default: 'Pseudo DAS data (OSA by OptaSoft)')
    - length_start (float): Starting depth/length value (default: 0.0)
    - length_interval (float): Distance between consecutive depth measurements (default: 1.0)
    - lengths (list/array): Array of depth/length values (dimension: nchannels)
    - length_unit (str): Unit of length measurement (default: 'm')
    - length_factor (float): Factor to convert length units (default: 1.0)
    - gauge_length (float): Gauge length parameter (default: 1.0)
    - gauge_length_unit (str): Unit of gauge length (default: 'm')
    - x, y, z (array): Coordinate information (default: empty arrays)
    - fmin, fmax (float): Frequency range limits (default: 0.0)
    - time_start (str): Start time in format 'YYYY-MM-DD HH:MM:SS.fff' (default: '2022-06-12 12:00:00.00')
    - time_interval (float): Time interval between samples (default: 1)
    - times (array): Timestamps array (dimension: nsamples)
    - time_unit (str): Unit of time measurement ('s', 'ms', 'us', default: 's')
    - dim1 (str): Name of first dimension (default: 'Time')
    - nchannels (int): Number of channels (depth measurements) (default: 100)
    - nsamples (int): Number of time samples (default: 100)
    - value_unit (str): Unit of measured values (default: 'Unknown')
    - data (numpy.ndarray): Main data array (shape: [nsamples, nchannels])
    - description (str): Description of the dataset (default: 'This format [.osa] is a DAS file format defined by OptaSoft.')
    - args (dict): Additional arguments for processing (default: {})
    """

    def __init__(self, dic={}, filepath=None, dataDictList=[]):
        """
        Initializes the DasDataset object.

        Args:
            dic (dict): Dictionary containing DAS dataset information
            filepath (str): Path to the source file
            dataDictList (list): List of dictionaries for multiple datasets
        """
        # Store list of data dictionaries for multiple datasets
        self.dataDictList = dataDictList        

        # Store the original file path
        self.filepath = filepath

        # If a dictionary is provided, use it as the data source
        if len(dic):
            # Store the provided dictionary
            self.dataDict = dic

            # Ensure lengths and times arrays exist in the dictionary
            if self.dataDict['lengths'] is None:
                self.dataDict['lengths'] = []

            if self.dataDict['times'] is None:
                self.dataDict['times'] = []

            # If no lengths were provided, calculate them using the property
            if not len(self.dataDict['lengths']):
                self.dataDict['lengths'] = self.lengths

            # If no times were provided, calculate them using the property
            if not len(self.dataDict['times']):
                self.dataDict['times'] = self.times

        else:
            # Create a default dataset with 100x100 ones matrix
            data = np.ones((100,100), dtype=np.float32)
        
            # Initialize with default values for a new DAS dataset
            self.dataDict = {
                            'version': '2.0',  # Format version
                            'data_type': 'DAS', # DAS-DTGS, DAS-FBE, DAS-FFT, DAS-LFDAS
                            'format': 'Pseudo DAS data (OSA by OptaSoft)',  # Data format description
                            
                            'length_start':0.,  # Starting depth/length value
                            'length_interval': 1.,  # Distance between consecutive depth measurements
                            'lengths':[], # measured depths or absolute lengths
                            'length_unit': 'm',  # Unit of length measurement
                            'length_factor': 1.,     # Factor to convert length units

                            'gauge_length': 1.,  # Gauge length parameter
                            'gauge_length_unit': 'm',  # Unit of gauge length

                            'x':[],  # Coordinate information
                            'y':[],  # Coordinate information
                            'z':[],   # Coordinate information

                            'fmin': 0.,  # Frequency range limits
                            'fmax': 0.,        
                            
                            'time_start': "2022-06-12 12:00:00.00",  # Start time in format 'YYYY-MM-DD HH:MM:SS.fff'
                            'time_interval': 1,  # Time interval between samples
                            'times': [], # timestamps
                            'time_unit': 's',  # Unit of time measurement ('s', 'ms', 'us')

                            'dim1': 'Time',  # Name of first dimension
                            'nchannels': 100,  # Number of channels (depth measurements)
                            'nsamples': 100,  # Number of time samples
                            'value_unit': 'Unknown',  # Unit of measured values
                            'data': data,  # Main data array (shape: [nsamples, nchannels])
                            'description':'This format [.osa] is a DAS file format defined by OptaSoft.',  # Description of the dataset
                            'args': {}}  # Additional arguments for processing
        
        # Variables for real-time/fetch mode 
        self.count = 0  # Counter for processing
        self.indices = []  # Indices for selection
        self.filepaths = []  # List of file paths

        
    @classmethod
    def fromOSA(cls, filepath, data_type='Raw', args={}):
        """
        Creates a DasDataset instance from an OSA file.

        Args:
            filepath (str): Path to the OSA file
            data_type (str): Type of data processing ('Raw', 'Accumulated', 'Differential')
            args (dict): Additional arguments for processing

        Returns:
            DasDataset: Instance of DasDataset loaded from OSA file
        """
        # Load the dictionary from the OSA file
        dataDict = load_dict(filepath)
        # Extract the start time string
        dt_str = dataDict['time_start']
        # Extract the starting length
        length_start = dataDict['length_start']
        
        # Get the main data array
        data = dataDict['data']
        
        # Process the data based on the requested type
        if data_type.lower() == 'accumulated':
            # Convert accumulated data to differential by taking differences
            data = np.diff(data, axis=0)  # Calculate differences along time axis
            # Restore the first row since diff reduces size by 1
            data = np.r_[data[0,:].reshape(1,-1), data]
            
        elif data_type.lower() == 'differential':
            # Convert differential data to accumulated by cumulatively summing
            data_ = np.cumsum(data, axis=0)  # Cumulative sum along time axis

            # Calculate mean across time for each channel
            dmean_ = np.mean(data_, axis=0).reshape(1,-1)
            # Create an array with repeated mean values for each time point
            dmean = np.repeat(dmean_, data.shape[0], axis=0)
            # Remove DC component by subtracting mean
            data = data_ -  dmean # remove DC
            
        # Update the data in the dictionary
        dataDict['data'] = data
                

        # Handle time and length delta adjustments if provided in args
        if not len(args):
            # Default to zero deltas if no arguments provided
            time_delta = 0.
            length_delta = 0.
        
        else:
            # Extract time delta from args with fallback options
            if 'time_delta' in args.keys():
                time_delta = args['time_delta']
            else:
                # Alternative key names for time delta
                if 'das_time_delta' in args.keys():
                    time_delta = args['das_time_delta']
                else:
                    time_delta = 0.

            # Extract length delta from args with fallback options
            if 'length_delta' in args.keys():
                length_delta = args['length_delta']
            else:
                # Alternative key names for length delta
                if 'das_length_delta' in args.keys():
                    length_delta = args['das_length_delta']
                else:
                    length_delta = 0.

        # Apply time delta adjustment if needed
        if time_delta != 0.:
            # Import datetime module locally
            import datetime
            # Create timedelta object from seconds
            tdelta_obj = datetime.timedelta(seconds=time_delta)
            # Parse the original datetime string and apply the time delta
            dt_obj = datetime.datetime.strptime(dt_str, '%Y-%m-%d %H:%M:%S.%f') + tdelta_obj
            # Format the adjusted datetime back to string
            dt_str = dt_obj.strftime("%Y-%m-%d %H:%M:%S.%f")

            # Update the start time in the dictionary
            dataDict['time_start'] = dt_str
            # Clear the existing times array as it's now invalid
            dataDict['times'] = []

        
        # Apply length delta adjustment if needed
        if length_delta != 0.:
            # Adjust the starting length
            length_start = length_start + length_delta
            # Update the starting length in the dictionary
            dataDict['length_start'] = length_start

            # Adjust existing length values if they exist
            if len(dataDict['lengths']):
                # Get the existing lengths array
                lengths = dataDict['lengths']

                if isinstance(lengths, list):
                    # Convert to numpy array if it's a list
                    lengths = np.array(lengths)

                # Add the delta to all length values
                dataDict['lengths'] = lengths + length_delta            
            
        # Create and return a new instance of the class with the processed data
        return cls(dataDict, filepath=filepath)


    def getDataDict(self):
        """
        Returns the main data dictionary.

        Returns:
            dict: The data dictionary containing all dataset information
        """
        return self.dataDict
    
    def getDataDictList(self):
        """
        Returns the list of data dictionaries.

        Returns:
            list: List of data dictionaries
        """
        return self.dataDictList


    @property
    def data(self):
        """
        Returns the main data array.

        Returns:
            numpy.ndarray: Main data array with shape [nsamples, nchannels]
        """
        return self.dataDict['data']    
    

    @property
    def dimRange(self):
        """
        Gets the range of time and length dimensions.

        Returns:
            tuple: (first_time, last_time, first_length, last_length)
        """
        # Get the time array and calculate min/max
        times = self.times
        first_time, last_time = times.min(), times.max()
        
        # Get the length array and calculate min/max
        lengths = self.lengths
        first_length, last_length = lengths.min(), lengths.max()

        return first_time, last_time, first_length, last_length
    
    @property
    def dt(self):
        """
        Gets the time interval between samples.

        Returns:
            float: Time interval in seconds
        """
        if len(self.dataDict):
            # Extract time interval and unit from dictionary
            dt = self.dataDict['time_interval']
            unit = self.dataDict['time_unit']

            # Convert to seconds based on the unit
            if unit == 's':
                return dt  # Already in seconds
            elif unit == 'ms':
                return dt/1000  # Convert milliseconds to seconds
            elif unit == 'us':
                return dt/1000000  # Convert microseconds to seconds

        else:
            # Default to 1 second if no data dictionary exists
            return 1.0

    @property
    def times(self):
        """
        Gets the array of timestamps.

        Returns:
            numpy.ndarray: Array of timestamps in seconds
        """
        if len(self.dataDict):
            # Get existing times array from dictionary
            times = self.dataDict['times']
            
            # Extract time parameters from dictionary
            time_start = self.dataDict['time_start']
            time_interval = self.dataDict['time_interval']
            time_unit = self.dataDict['time_unit']
            ntimes = self.dataDict['nsamples']

            # If no times array exists, generate one using TimeStamps class
            if not len(times):
                timesStamps = TimeStamps(time_start, time_interval, time_unit, ntimes)
                times = timesStamps.timestamps 

                # Adjust array length if necessary
                if len(times) > ntimes:
                    n = len(times) - ntimes
                    times = times[:-n]
                
                elif len(times) < ntimes:
                    # Extend the times array if it's shorter than expected
                    import datetime 
                    nt = ntimes - len(times)
                    dt_start_stamp = times[-1]
                    dt_start_obj = datetime.datetime.fromtimestamp(dt_start_stamp)

                    # Add additional timestamps to reach required length
                    for i in range(nt):
                        dt_end_obj = dt_start_obj + datetime.timedelta(seconds=(i+1)*time_interval)            
                        dt_stamp = datetime.datetime.timestamp(dt_end_obj)
                        times = np.append(times, dt_stamp)
        

            # Convert to numpy array if it's a list
            if isinstance(times, list):
                times = np.array(times)
                
            # Ensure the array has the correct length
            if len(times) > ntimes:
                n = len(times) - ntimes
                times = times[:-n]
            
            # Convert to appropriate units
            unit = self.dataDict['time_unit']

            if unit == 's':
                return times  # Already in seconds
            elif unit == 'ms':
                return times/1000  # Convert milliseconds to seconds
            elif unit == 'us':
                return times/1000000  # Convert microseconds to seconds
 
        else:
            # Return empty array if no data dictionary exists
            return []

    @property
    def timesRelative(self):
        """
        Gets the relative timestamps (starting from 0).

        Returns:
            numpy.ndarray: Array of relative timestamps
        """
        # Get the absolute times array
        times = self.times

        if len(times):
            # Subtract the first time value to make all times relative to start
            times = times - times[0]
            return times

        else:
            # Return empty array if no times exist
            return []
    
    @property
    def dl(self):
        """
        Gets the length interval between channels.

        Returns:
            float: Length interval in meters
        """
        if len(self.dataDict):
            # Extract length interval and unit from dictionary
            dl = self.dataDict['length_interval']
            unit = self.dataDict['length_unit']

            # Convert to meters based on the unit
            if unit == 'm':
                return dl  # Already in meters
            elif unit == 'km':
                return dl * 1000  # Convert kilometers to meters
            elif unit == 'ft':
                return dl * 0.3048  # Convert feet to meters

        else:
            # Default to 1 meter if no data dictionary exists
            return 1.0

    @property
    def lengths(self):
        """
        Gets the array of length/depth values.

        Returns:
            numpy.ndarray: Array of length/depth values in meters
        """
        if len(self.dataDict):
            # Get existing lengths array from dictionary
            lengths = self.dataDict['lengths']

            # If no lengths array exists, generate one based on parameters
            if not len(lengths):
                lstart = self.dataDict['length_start']  # Starting length
                dl = self.dataDict['length_interval']    # Length interval
                nchannels = self.dataDict['nchannels']   # Number of channels

                # Create an array of length values
                lengths = np.arange(lstart, lstart + nchannels * dl, dl)                

            # Convert to numpy array if it's a list
            if isinstance(lengths, list):
                lengths = np.array(lengths)

            # Convert to meters based on the unit
            unit = self.dataDict['length_unit']

            if unit == 'm':
                return lengths  # Already in meters
            elif unit == 'km':
                return lengths * 1000  # Convert kilometers to meters
            elif unit == 'ft':
                return lengths * 0.3048  # Convert feet to meters

        else:
            # Return empty array if no data dictionary exists
            return np.array([])


    def toMAT(self, filepath, dataDict={}):
        """
        Saves the dataset to a MATLAB .mat file.

        Args:
            filepath (str): Path to save the .mat file
            dataDict (dict): Dictionary to save (uses internal data if empty)
        """
        if len(dataDict):
            # Save the provided dictionary to .mat file
            sio.savemat(filepath, dataDict) 

        else:
            # Save the internal data dictionary if none provided
            if len(self.dataDict):
                sio.savemat(filepath, self.dataDict) 


    def toDict(self, filepath, dataDict={}):
        """
        Saves the dataset to a dictionary file (.osa format).

        Args:
            filepath (str): Path to save the dictionary file
            dataDict (dict): Dictionary to save (uses internal data if empty)
        """
        if len(dataDict):
            # Save the provided dictionary to file
            save_dict(dataDict, filepath) 

        else:
            # Save the internal data dictionary if none provided
            if len(self.dataDict):
                save_dict(self.dataDict, filepath) 

    def toNPZ(self, filepath, dataDict={}):
        """
        Saves the dataset to a compressed NumPy .npz file.

        Args:
            filepath (str): Path to save the .npz file
            dataDict (dict): Dictionary to save (uses internal data if empty)
        """
        if len(dataDict):
            # Save the provided dictionary to .npz file
            np.savez(filepath, **dataDict) 

        else:
            # Save the internal data dictionary if none provided
            if len(self.dataDict):
                dic = self.dataDict
                np.savez(filepath, **dic) 
    
    def toCSV(self, filepath, dataDict={}, args={}):
        """
        Saves the dataset to a CSV file.

        Args:
            filepath (str): Path to save the CSV file
            dataDict (dict): Dictionary to save (uses internal data if empty)
            args (dict): Arguments for CSV formatting including datetime_format and csv_format
        """
        if not len(dataDict):
            # Use internal data dictionary if none provided
            dataDict = self.dataDict 
        
        # Extract required arguments for CSV formatting
        datetime_format = args['datetime_format']
        csv_format = args['csv_format']
        
        if csv_format.lower() == 'generic':
            # Prepare column headers with formatted datetime strings
            columns = []
            
            import datetime 
            
            # Convert each timestamp to the specified datetime format
            for timestamp in self.times:
                dt_obj = datetime.datetime.fromtimestamp(timestamp)
                
                # Format according to specified datetime format
                if datetime_format == 'YYYY/MM/DD HH:MM:SS.ff':
                    dt_str = datetime.datetime.strftime(dt_obj, '%Y/%m/%d %H:%M:%S.%f') 
                elif datetime_format == 'YYYY/MM/DD HH:MM:SS':
                    dt_str = datetime.datetime.strftime(dt_obj, '%Y/%m/%d %H:%M:%S') 
                elif datetime_format == 'MM/DD/YYYY HH:MM:SS':
                    dt_str = datetime.datetime.strftime(dt_obj, '%m/%d/%Y %H:%M:%S') 
                elif datetime_format == 'MM/DD/YYYY HH:MM':
                    dt_str = datetime.datetime.strftime(dt_obj, '%m/%d/%Y %H:%M') 
                elif datetime_format == 'DD/MM/YYYY HH:MM:SS':
                    dt_str = datetime.datetime.strftime(dt_obj, '%d%m//%Y %H:%M:%S') 
                elif datetime_format == 'DD/MM/YYYY HH:MM':
                    dt_str = datetime.datetime.strftime(dt_obj, '%d/%m/%Y %H:%M')
                    
                columns.append(dt_str)
                
            # Insert 'Depth' as the first column
            columns.insert(0, 'Depth')
                    
            # Transpose the data for CSV format (depths as rows, times as columns)
            data = dataDict['data']
            data = data.T      
            
            # Create a length array and reshape it to column vector
            lengths = self.lengths
            lengths = lengths.reshape(-1,1)                   
            
            # Method 1: Combine lengths and data arrays and create DataFrame
            data_all = np.c_[lengths, data] 
            df= pd.DataFrame(data_all, columns=columns)
            df.to_csv(filepath, index=False)     
    
    def getFilename(self, dataDict, input_filepath, format='.osa', naming='Original'):
        """
        Generates a filename based on the specified naming convention.

        Args:
            dataDict (dict): Dictionary containing dataset information
            input_filepath (str): Original input file path
            format (str): File extension/format (e.g., '.osa', '.csv')
            naming (str): Naming convention ('Original', 'DateTime', etc.)

        Returns:
            str: Generated filename
        """
        # Extract the original filename and extension
        basename = os.path.basename(input_filepath)
        fname_origin = os.path.splitext(basename)[0]

        # Determine the naming convention
        if naming.lower() == 'original':
            # Use original filename
            fname = fname_origin

        elif naming.lower() == 'datetime':
            # Use start time as filename
            dt_strings = dataDict['time_start']
            dt_strs = dt_strings.replace(':', '')  # Remove colons
            dt_str = dt_strs.replace('-', '')      # Remove hyphens
            dt_str = dt_str.replace(' ', '_')      # Replace space with underscore
            fname = dt_str
        
        elif naming.lower() == 'datetime_original':
            # Combine datetime and original name
            dt_strings = dataDict['time_start']
            dt_strs = dt_strings.replace(':', '')
            dt_str = dt_strs.replace('-', '')
            dt_str = dt_str.replace(' ', '_')
            fname = dt_str + '_' + fname_origin
        
        elif naming.lower() == 'original_datetime':
            # Combine original name and datetime
            dt_strings = dataDict['time_start']
            dt_strs = dt_strings.replace(':', '')
            dt_str = dt_strs.replace('-', '')
            dt_str = dt_str.replace(' ', '_')
            fname = fname_origin + '_' + dt_str
        
        # Add the specified format extension
        filename = fname + format

        return filename 

    def getBasename(self, dataDict, input_filepath, naming='Original'):
        """
        Generates a base filename without extension based on the specified naming convention.

        Args:
            dataDict (dict): Dictionary containing dataset information
            input_filepath (str): Original input file path
            naming (str): Naming convention ('Original', 'DateTime', etc.)

        Returns:
            str: Generated base filename without extension
        """
        # Extract the original filename and extension
        basename = os.path.basename(input_filepath)
        fname_origin = os.path.splitext(basename)[0]

        # Determine the naming convention
        if naming.lower() == 'original':
            # Use original filename
            fname = fname_origin

        elif naming.lower() == 'datetime':
            # Use start time as filename
            dt_strings = dataDict['time_start']
            dt_strs = dt_strings.replace(':', '')  # Remove colons
            dt_str = dt_strs.replace('-', '')      # Remove hyphens
            dt_str = dt_str.replace(' ', '_')      # Replace space with underscore
            fname = dt_str
        
        elif naming.lower() == 'datetime_original':
            # Combine datetime and original name
            dt_strings = dataDict['time_start']
            dt_strs = dt_strings.replace(':', '')
            dt_str = dt_strs.replace('-', '')
            dt_str = dt_str.replace(' ', '_')
            fname = dt_str + '_' + fname_origin
        
        elif naming.lower() == 'original_datetime':
            # Combine original name and datetime
            dt_strings = dataDict['time_start']
            dt_strs = dt_strings.replace(':', '')
            dt_str = dt_strs.replace('-', '')
            dt_str = dt_str.replace(' ', '_')
            fname = fname_origin + '_' + dt_str
        
        return fname
    
    def save(self, filepath='das.osa', format='.osa', naming='Original', dataDict={}, args={}):
        """
        Saves the dataset to a file in the specified format.

        Args:
            filepath (str): Path to save the file
            format (str): File format ('.osa', '.npz', '.mat', '.csv')
            naming (str): Naming convention for the output file
            dataDict (dict): Dictionary to save (uses internal data if empty)
            args (dict): Additional arguments for saving
        """
        # Check if we're saving in-place
        inplace_flag = 'Off'

        if len(args):
            if 'inplace_flag' in args.keys():
                inplace_flag = args['inplace_flag']
        
        if not len(dataDict):
            # Use internal data dictionary if none provided
            dataDict = self.dataDict
        
        if inplace_flag.lower() == 'off':
            # Create new filename based on naming convention
            outdir = os.path.dirname(filepath)
            basename = os.path.basename(filepath)
            fname_origin = os.path.splitext(basename)[0]

            if naming.lower() == 'original':
                fname = fname_origin
            elif naming.lower() == 'datetime':
                dt_strings = dataDict['time_start']
                dt_strs = dt_strings.replace(':', '')
                dt_str = dt_strs.replace('-', '')
                dt_str = dt_str.replace(' ', '_')
                fname = dt_str
            elif naming.lower() == 'datetime_original':
                dt_strings = dataDict['time_start']
                dt_strs = dt_strings.replace(':', '')
                dt_str = dt_strs.replace('-', '')
                dt_str = dt_str.replace(' ', '_')
                fname = dt_str + '_' + fname_origin
            elif naming.lower() == 'original_datetime':
                dt_strings = dataDict['time_start']
                dt_strs = dt_strings.replace(':', '')
                dt_str = dt_strs.replace('-', '')
                dt_str = dt_str.replace(' ', '_')
                fname = fname_origin + '_' + dt_str
            
            outfile = transform_separator(os.path.join(outdir, fname + format))
        
        else:
            # Use original file path for in-place save
            outfile = self.filepath
 
        # Handle single dataset or multiple datasets
        if not len(self.dataDictList):            
            # Save single dataset in specified format
            if format.lower() == '.osa':
                self.toDict(outfile, dataDict=dataDict)
            elif format.lower() == '.npz':
                self.toNPZ(outfile, dataDict=dataDict)
            elif format.lower() == '.mat':
                self.toMAT(outfile, dataDict=dataDict)
            elif format.lower() == '.csv':
                self.toCSV(outfile, dataDict=dataDict, args=args)
        
        else:
            # Process multiple datasets
            for i, dataDict in enumerate(self.dataDictList):       
                if 'proc_type' in dataDict.keys():
                    proc_type = dataDict['proc_type']
                    dataset_name = dataDict['dataset_name']                
                                    
                    folder_name = dataset_name
                    outdir_new = os.path.join(outdir, folder_name)   
                    fname_new = fname + '_' + dataset_name

                else:
                    outdir_new  = os.path.join(outdir, 'PROC_DATA')
                    fname_new = fname + '_PROC_' + str(i+1)

                create_folder(outdir_new)                

                outfile = transform_separator(os.path.join(outdir_new, fname_new + format))

                if format.lower() == '.osa':
                    self.toDict(outfile, dataDict)
                elif format.lower() == '.npz':
                    self.toNPZ(outfile, dataDict)
                elif format.lower() == '.mat':
                    self.toMAT(outfile, dataDict)
                elif format.lower() == '.csv':
                    self.toCSV(outfile, dataDict=dataDict, args=args)
    
    def plotWaterfall2D(self, args={}, dfMarker=None, dfZone=None, ax=None, show=True):
        """
        Plots a 2D waterfall plot of the DAS data.

        Args:
            args (dict): Plotting arguments including colormap, interpolation, etc.
            dfMarker (DataFrame): DataFrame with marker positions (optional)
            dfZone (DataFrame): DataFrame with zone information (optional)
            ax (matplotlib.axes): Axes object to plot on (optional)
            show (bool): Whether to display the plot immediately
        """
        # Set default arguments if none provided
        if not len(args):
            args = {
                    'das_channel_clip': 'Off',
                    'das_channel_mode': 'Channel',
                    'das_channel_min': 0.,
                    'das_channel_max': 1000.,
                    'das_sample_clip': 'Off',
                    'das_sample_mode': 'Sample',
                    'das_sample_min': 0.,
                    'das_sample_max': 1000.,         
                    'cmap': 'waterfall',
                    'plot_type': 'imshow', 
                    'interpolation': 'bicubic',
                    'vmin': 0.0,
                    'vmax': 1.0,
                    'xlabel': ' ',
                    'ylabel': ' ',
                    'value_unit': 'Unknown',
                    'markersize': 10.,
                    'linewidth': 1.0,
                    'y_major_locator_base': 20.0,
                    'y_minor_locator_base': 5.0,
                    'locus_mode': 'Length',
                    'language': 'EN',
            }
        
        # Create figure and axes if not provided
        if ax is None:
            fig, ax = plt.subplots(1,1, figsize=(6, 4), tight_layout=True)    
            
        # Get language setting
        if 'language' in args.keys():
            language = args['language']
        else:
            language = 'EN'
            
        # Extract plotting parameters
        cmap = args['cmap']
        interp = args['interpolation']
        markersize = args['markersize']
        linewidth = args['linewidth']
        plot_type = args['plot_type']
        y_major_locator_base = args['y_major_locator_base']
        y_minor_locator_base = args['y_minor_locator_base']

        vmin = args['vmin']
        vmax = args['vmax']

        xlabel = args['xlabel']
        ylabel = args['ylabel']
        cbar_label = args['cbar_label']

        # Get the DAS data and related parameters
        das_data = self.data
        dt = self.dt
        das_dt = dt 
        dl = self.dl 

        lengths = self.lengths
        timestamps = self.times

        dt_min = timestamps.min()
        dt_max = timestamps.max() 
        
        y_lims = [lengths.min(), lengths.max()]

        # Set font for Chinese characters if needed
        if language.lower() == 'cn':
            plt.rcParams['font.sans-serif']=['Microsoft YaHei']
            plt.rcParams['axes.unicode_minus']=False

        # Create the main plot depending on the plot type
        if plot_type.lower() == 'imshow':
            import datetime 

            # Convert datetime limits for matplotlib
            x_lims = list(map(datetime.datetime.fromtimestamp, [dt_min, dt_max]))
            x_lims = mdates.date2num(x_lims)

            # Create the image plot with proper extent
            ha = ax.imshow(das_data.T,  vmin=vmin, vmax=vmax, extent=[x_lims[0], x_lims[1],  y_lims[1], y_lims[0]], cmap=cmap,
                    aspect='auto', interpolation=interp)
            
        elif plot_type.lower() == 'pcolormesh':
            y = self.lengths
            x = self.times

            import datetime 
            x = list(map(datetime.datetime.fromtimestamp, x))
            x_lims = x 

            X, Y = np.meshgrid(x, y)

            nx, ny = X.shape
            nch, nt = das_data.T.shape

            # Adjust meshgrid dimensions if needed
            if nx > nch:
                X = X[:nch-nx, :]
                Y = Y[:nch-nx, :]

            if ny > nt:
                X = X[:,:nt-ny]
                Y = Y[:,:nt-ny]                

            ha = ax.pcolormesh(X, Y, das_data.T,  vmin=vmin, vmax=vmax, cmap=cmap, shading=interp)
            ax.invert_yaxis()
        
        # Format the x-axis as dates
        ax.xaxis_date()
        date_format = mdates.DateFormatter('%H:%M:%S')
        ax.xaxis.set_major_formatter(date_format)

        # Rotate x-axis labels for better readability
        fig.autofmt_xdate()

        # Set title based on language
        if language.lower() == 'cn':            
            title= 'DAS 瀑布图'
        else:
            title= 'DAS Waterfall'

        dt_str = self.dataDict['time_start']
        title = title + ' | ' + dt_str
        
        ax.set_xlabel(xlabel, fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(title, fontsize=12)     

        ax.tick_params(axis='x', labelsize=10)
        ax.tick_params(axis='y', labelsize=10)    
        
        # Add colorbar
        cbar = fig.colorbar(ha, ax=ax, ticks=[vmin, (vmin+vmax)/2, vmax])    
        cbar.ax.set_ylabel(cbar_label, rotation=270,  labelpad=15, fontsize=10)
        ha.figure.axes[1].tick_params(axis="y", labelsize=10)
        cbar.ax.tick_params(labelsize=10) 

        # Add markers and zones if provided
        ch_mode = args['locus_mode']

        if dfMarker is not None:
            marker_depths = dfMarker['depth'].values
        else:
            marker_depths = []
       
        # Process zone boundaries if provided
        if dfZone is not None:
            ch_starts = dfZone['top'].astype(np.float).values
            ch_ends = dfZone['bottom'].astype(np.float).values
        else:
            ch_starts = []    
            ch_ends = []

        # Draw horizontal lines for zone starts
        if len(ch_starts):
            if ch_mode.lower() == 'channel':
                ch_starts = ch_starts*dl + lengths[0]
            
            for cstart in ch_starts:
                ax.axhline(y=cstart, linestyle='--', linewidth=linewidth, color='w') 
        
        # Draw horizontal lines for zone ends
        if len(ch_ends):
            if ch_mode.lower() == 'channel':
                ch_ends = ch_ends*dl + lengths[0]
            
            for cend in ch_ends:
                ax.axhline(y=cend, linestyle='--', linewidth=linewidth, color='w')  
            
        # Add markers at specific depths
        if len(marker_depths):
            if ch_mode.lower() == 'channel':
                marker_depths = marker_depths*dl + lengths[0]

            ncluster = len(marker_depths)
            cx = np.array([x_lims[0]]*ncluster)

            ax.plot(cx, marker_depths, color='yellow', marker='>', linestyle='None', markersize=markersize)
            
        # Set major and minor tick locators
        ax.yaxis.set_major_locator(MultipleLocator(y_major_locator_base))
        ax.yaxis.set_minor_locator(MultipleLocator(y_minor_locator_base))
        
        # Show the plot if requested
        if show == True:
            plt.show()


# %%
if __name__ == '__main__':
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
