#!/usr/bin/env python3
"""
Logging Configuration for IoT Trust Simulation Framework

This module provides centralized logging configuration to suppress
unnecessary debug messages and optimize performance.
"""

import logging
import os
import warnings
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

def configure_logging(verbose=False):
    """
    Configure logging for the simulation framework
    
    Args:
        verbose: If True, enable debug logging. If False, suppress debug messages.
    """
    
    # Set logging level
    if verbose:
        log_level = logging.DEBUG
    else:
        log_level = logging.INFO
    
    # Configure root logger
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Suppress specific logger debug messages
    if not verbose:
        # Suppress matplotlib font manager debug messages
        logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
        
        # Suppress PIL debug messages
        logging.getLogger('PIL.PngImagePlugin').setLevel(logging.WARNING)
        logging.getLogger('PIL').setLevel(logging.WARNING)
        
        # Suppress matplotlib colorbar debug messages
        logging.getLogger('matplotlib.colorbar').setLevel(logging.WARNING)
        
        # Suppress matplotlib general debug messages
        logging.getLogger('matplotlib').setLevel(logging.WARNING)
        
        # Suppress scipy debug messages
        logging.getLogger('scipy').setLevel(logging.WARNING)
        
        # Suppress numpy debug messages
        logging.getLogger('numpy').setLevel(logging.WARNING)
        
        # Suppress sklearn debug messages
        logging.getLogger('sklearn').setLevel(logging.WARNING)
    
    # Configure matplotlib to suppress debug output
    configure_matplotlib(verbose)
    
    # Configure PIL to suppress debug output
    configure_pil(verbose)
    
    # Suppress warnings
    if not verbose:
        warnings.filterwarnings('ignore', category=UserWarning)
        warnings.filterwarnings('ignore', category=FutureWarning)
        warnings.filterwarnings('ignore', category=DeprecationWarning)

def configure_matplotlib(verbose=False):
    """
    Configure matplotlib to suppress debug messages and optimize performance
    
    Args:
        verbose: If True, enable matplotlib debug output
    """
    import matplotlib.pyplot as plt
    
    # Set matplotlib logging level
    if not verbose:
        matplotlib.set_loglevel('warning')
    
    # Configure matplotlib backend
    matplotlib.use('Agg')  # Use non-interactive backend
    
    # Set matplotlib parameters to reduce debug output
    plt.rcParams.update({
        'figure.max_open_warning': 0,  # Suppress figure warning
        'font.size': 10,
        'axes.titlesize': 12,
        'axes.labelsize': 10,
        'xtick.labelsize': 8,
        'ytick.labelsize': 8,
        'legend.fontsize': 9,
        'figure.titlesize': 14
    })
    
    # Disable matplotlib debug output
    if not verbose:
        plt.ioff()  # Turn off interactive mode

def configure_pil(verbose=False):
    """
    Configure PIL to suppress debug messages
    
    Args:
        verbose: If True, enable PIL debug output
    """
    
    # Suppress PIL debug output
    if not verbose:
        # Set PIL logging level
        logging.getLogger('PIL').setLevel(logging.ERROR)
        
        # Disable PIL debug mode
        Image.MAX_IMAGE_PIXELS = None  # Allow large images without warnings

def get_logger(name):
    """
    Get a logger instance with proper configuration
    
    Args:
        name: Logger name
        
    Returns:
        Configured logger instance
    """
    return logging.getLogger(name)

def log_simulation_start(simulation_name, config):
    """
    Log simulation start with configuration details
    
    Args:
        simulation_name: Name of the simulation
        config: Simulation configuration object
    """
    logger = get_logger('SimulationRunner')
    logger.info(f"🚀 Starting {simulation_name}")
    logger.info(f"📊 Configuration: {config.num_devices} devices, "
               f"{config.num_time_steps} time steps, "
               f"{config.adversary_ratio:.1%} adversary ratio")

def log_simulation_complete(simulation_name, duration):
    """
    Log simulation completion with duration
    
    Args:
        simulation_name: Name of the simulation
        duration: Simulation duration in seconds
    """
    logger = get_logger('SimulationRunner')
    logger.info(f"✅ {simulation_name} completed in {duration:.1f} seconds")

def log_error(error_msg, exception=None):
    """
    Log error with optional exception details
    
    Args:
        error_msg: Error message
        exception: Optional exception object
    """
    logger = get_logger('ErrorHandler')
    if exception:
        logger.error(f"❌ {error_msg}: {str(exception)}")
    else:
        logger.error(f"❌ {error_msg}")

def log_warning(warning_msg):
    """
    Log warning message
    
    Args:
        warning_msg: Warning message
    """
    logger = get_logger('WarningHandler')
    logger.warning(f"⚠️ {warning_msg}")

def log_info(info_msg):
    """
    Log info message
    
    Args:
        info_msg: Info message
    """
    logger = get_logger('InfoHandler')
    logger.info(f"ℹ️ {info_msg}")

def log_success(success_msg):
    """
    Log success message
    
    Args:
        success_msg: Success message
    """
    logger = get_logger('SuccessHandler')
    logger.info(f"✅ {success_msg}")

# Initialize logging configuration
configure_logging(verbose=False)