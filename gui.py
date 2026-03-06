import sys
import os
import h5py
import numpy as np
from PyQt5.QtWidgets import (QApplication, QMainWindow, QVBoxLayout, QHBoxLayout, 
                             QWidget, QSlider, QLabel, QPushButton, QFileDialog,
                             QSpinBox, QGroupBox, QGridLayout, QMessageBox)
from PyQt5.QtCore import Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QPixmap, QPainter, QPen, QColor, QFont, QTransform
import pyqtgraph as pg
from PyQt5.QtWidgets import QGraphicsProxyWidget
import pandas as pd
from datetime import datetime
import re
from PIL import Image
import io
import argparse

class StageImageViewer(QMainWindow):
    def __init__(self, data_folder_path=None):
        super().__init__()
        
        # Store the data folder path
        self.data_folder_path = data_folder_path
        
        # Auto-discover file paths
        self.h5_file_path = None
        self.images_folder_path = None
        self.tracking_file_path = None
        
        if self.data_folder_path:
            self.discover_files()
        
        # Store the application instance
        self.app = QApplication.instance()
        
        # Initialize variables
        self.current_frame = 0
        self.times = None
        self.stage_x = None
        self.stage_y = None
        self.temperature = None  # Add temperature data
        self.image_df = None
        self.scale_factor = 13852.0  # stage units per image pixel (default to 13852.0)
        self.image_size = (100, 100)  # assumed image size in pixels
        self.image_cache = {}  # Cache for loaded images
        self.max_display_images = 5  # Maximum number of images to display at once
        self.time_tolerance = 0.5  # Reduced time tolerance for better performance
        self.initial_limits_set = False  # Flag to track if initial plot limits have been set
        self.view_state = None  # Store the view state
        
        # Tracking data variables
        self.occupancy_matrix = None
        self.tracks_matrix = None
        self.show_tracking_points = True  # Toggle for showing tracking points
        self.velocity_data = []  # Store velocity data
        self.velocity_times = []  # Store corresponding times
        self.midpoint_x = []
        self.midpoint_y = []
        self.midpoint_times = []
        
        # Distance data variables
        self.distance_data = []  # Store distance between points 1 and 3
        self.distance_times = []  # Store corresponding times
        self.interpolated_distance_data = []  # Store interpolated distance data
        
        # Distance 1-2 data variables
        self.distance_12_data = []  # Store distance between points 1 and 2
        self.distance_12_times = []  # Store corresponding times
        self.interpolated_distance_12_data = []  # Store interpolated distance 1-2 data
        
        # Set up the UI
        self.init_ui()
        
        # Set up keyboard shortcuts
        self.setup_keyboard_shortcuts()
        
        # Auto-load default files
        self.auto_load_default_files()
        
        # Enable mouse tracking for hover events
        self.setMouseTracking(True)
        
    def init_ui(self):
        self.setWindowTitle('Stage Image Viewer')
        self.setGeometry(100, 100, 1600, 900)  # Make window larger
        
        # Main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QHBoxLayout(main_widget)  # Changed to horizontal layout
        
        # Left panel for controls
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        left_panel.setMaximumWidth(600)  # Increased from 400 to 600 pixels
        
        # File loading section
        file_group = QGroupBox("File Loading")
        file_layout = QVBoxLayout(file_group)  # Changed to vertical for better fit
        
        self.load_h5_btn = QPushButton("Load H5 File")
        self.load_h5_btn.clicked.connect(self.load_h5_file)
        file_layout.addWidget(self.load_h5_btn)
        
        self.load_images_btn = QPushButton("Load Images Directory")
        self.load_images_btn.clicked.connect(self.load_images_directory)
        file_layout.addWidget(self.load_images_btn)
        
        self.file_label = QLabel("No files loaded")
        self.file_label.setWordWrap(True)
        file_layout.addWidget(self.file_label)
        
        left_layout.addWidget(file_group)
        
        # Control section
        control_group = QGroupBox("Controls")
        control_layout = QVBoxLayout(control_group)  # Changed to vertical layout
        
        # Time slider
        time_layout = QHBoxLayout()
        time_layout.addWidget(QLabel("Time:"))
        self.time_slider = QSlider(Qt.Horizontal)
        self.time_slider.setMinimum(0)
        self.time_slider.setMaximum(100)
        self.time_slider.valueChanged.connect(self.on_time_changed)
        time_layout.addWidget(self.time_slider)
        control_layout.addLayout(time_layout)
        
        # Frame controls
        frame_layout = QHBoxLayout()
        frame_layout.addWidget(QLabel("Frame:"))
        self.frame_spinbox = QSpinBox()
        self.frame_spinbox.setMinimum(0)
        self.frame_spinbox.setMaximum(100)
        self.frame_spinbox.valueChanged.connect(self.on_frame_changed)
        frame_layout.addWidget(self.frame_spinbox)
        control_layout.addLayout(frame_layout)
        
        # Scale factor control
        scale_layout = QHBoxLayout()
        scale_layout.addWidget(QLabel("Scale:"))
        self.scale_slider = QSlider(Qt.Horizontal)
        self.scale_slider.setMinimum(1000)  # 1000 stage units per pixel
        self.scale_slider.setMaximum(50000)  # 50000 stage units per pixel
        self.scale_slider.setValue(13852)  # 13852 stage units per pixel default
        self.scale_slider.valueChanged.connect(self.on_scale_changed)
        scale_layout.addWidget(self.scale_slider)
        self.scale_label = QLabel("13852.0")
        scale_layout.addWidget(self.scale_label)
        control_layout.addLayout(scale_layout)
        
        # Navigation buttons
        nav_layout = QHBoxLayout()
        self.prev_btn = QPushButton("Previous (N)")
        self.prev_btn.clicked.connect(self.previous_frame)
        nav_layout.addWidget(self.prev_btn)
        
        self.next_btn = QPushButton("Next (M)")
        self.next_btn.clicked.connect(self.next_frame)
        nav_layout.addWidget(self.next_btn)
        control_layout.addLayout(nav_layout)
        
        # Time display
        self.time_label = QLabel("Time: --")
        control_layout.addWidget(self.time_label)
        
        # Tracking points toggle
        self.tracking_toggle_btn = QPushButton("Hide Tracking Points (T)")
        self.tracking_toggle_btn.setCheckable(True)
        self.tracking_toggle_btn.setChecked(True)  # Start with tracking points visible
        self.tracking_toggle_btn.clicked.connect(self.toggle_tracking_points)
        control_layout.addWidget(self.tracking_toggle_btn)
        
        left_layout.addWidget(control_group)
        
        # Combined temperature and velocity plot section
        plot_group = QGroupBox("Temperature & Velocity")
        plot_layout = QVBoxLayout(plot_group)
        
        # PyQtGraph plot widget for combined temperature and velocity with dual Y-axes
        self.combined_plot_widget = pg.PlotWidget(parent=left_panel)
        self.combined_plot_widget.setBackground('w')  # White background
        self.combined_plot_widget.setLabel('bottom', 'Frame')
        self.combined_plot_widget.setTitle('Temperature & Velocity Over Time')
        self.combined_plot_widget.showGrid(x=True, y=True)
        self.combined_plot_widget.setFixedHeight(200)  # Reduced from 300 to 200 pixels
        
        # Create left Y-axis for temperature (primary axis)
        self.temp_axis = self.combined_plot_widget.getAxis('left')
        self.temp_axis.setLabel('Temperature (°C)', color='red')
        self.temp_axis.setPen(pg.mkPen(color='red'))
        self.temp_axis.setTextPen(pg.mkPen(color='red'))
        
        # Create right Y-axis for velocity (secondary axis)
        self.vel_axis = self.combined_plot_widget.getAxis('right')
        self.vel_axis.setLabel('Velocity', color='blue')
        self.vel_axis.setPen(pg.mkPen(color='blue'))
        self.vel_axis.setTextPen(pg.mkPen(color='blue'))
        self.vel_axis.setTickFont(QFont('Arial', 8))
        self.vel_axis.setStyle(tickTextOffset=5)
        
        # Make sure the right axis is visible
        self.vel_axis.setVisible(True)
        self.vel_axis.show()
        
        # Create temperature plot item (left y-axis)
        self.temp_plot_item = pg.PlotDataItem(pen=pg.mkPen(color='red', width=2), name='Temperature')
        self.combined_plot_widget.addItem(self.temp_plot_item)
        
        # Create velocity plot item (right y-axis) - add to main plot widget
        self.vel_plot_item = pg.PlotDataItem(pen=pg.mkPen(color='blue', width=2), name='Velocity')
        self.combined_plot_widget.addItem(self.vel_plot_item)
        
        # Initialize velocity plot with empty data so it appears immediately
        self.vel_plot_item.setData([], [])
        
        # Set initial velocity axis range to make it visible
        self.vel_axis.setRange(-100, 100)  # Set a default range to make the axis visible
        
        # Create current position markers
        self.temp_current_pos = pg.ScatterPlotItem(
            [], [], 
            pen=None, 
            symbol='o', 
            size=8, 
            brush='black'
        )
        self.combined_plot_widget.addItem(self.temp_current_pos)
        
        self.vel_current_pos = pg.ScatterPlotItem(
            [], [], 
            pen=None, 
            symbol='o', 
            size=8, 
            brush='black'
        )
        self.combined_plot_widget.addItem(self.vel_current_pos)
        
        # Add legend
        legend = pg.LegendItem(offset=(30, 30))
        legend.addItem(self.temp_plot_item, 'Temperature')
        legend.addItem(self.vel_plot_item, 'Velocity')
        
        plot_layout.addWidget(self.combined_plot_widget)
        left_layout.addWidget(plot_group)
        
        # Distance plot section
        distance_group = QGroupBox("Point Distance")
        distance_layout = QVBoxLayout(distance_group)
        
        # PyQtGraph plot widget for distance between first and third points
        self.distance_plot_widget = pg.PlotWidget(parent=left_panel)
        self.distance_plot_widget.setBackground('w')  # White background
        self.distance_plot_widget.setLabel('left', 'Distance (stage units)')
        self.distance_plot_widget.setLabel('bottom', 'Frame')
        self.distance_plot_widget.setTitle('Distance Between Points 1 & 3')
        self.distance_plot_widget.showGrid(x=True, y=True)
        self.distance_plot_widget.setFixedHeight(200)  # Set to 200 pixels
        
        # Create distance plot item
        self.distance_plot_item = pg.PlotDataItem(pen=pg.mkPen(color='green', width=2), name='Distance')
        self.distance_plot_widget.addItem(self.distance_plot_item)
        
        # Create current position marker
        self.distance_current_pos = pg.ScatterPlotItem(
            [], [], 
            pen=None, 
            symbol='o', 
            size=8, 
            brush='black'
        )
        self.distance_plot_widget.addItem(self.distance_current_pos)
        
        # Initialize distance plot with empty data
        self.distance_plot_item.setData([], [])
        
        distance_layout.addWidget(self.distance_plot_widget)
        left_layout.addWidget(distance_group)
        
        # Distance 1-2 plot section
        distance_12_group = QGroupBox("Points 1-2 Distance")
        distance_12_layout = QVBoxLayout(distance_12_group)
        
        # PyQtGraph plot widget for distance between first and second points
        self.distance_12_plot_widget = pg.PlotWidget(parent=left_panel)
        self.distance_12_plot_widget.setBackground('w')  # White background
        self.distance_12_plot_widget.setLabel('left', 'Distance (stage units)')
        self.distance_12_plot_widget.setLabel('bottom', 'Frame')
        self.distance_12_plot_widget.setTitle('Distance Between Points 1 & 2')
        self.distance_12_plot_widget.showGrid(x=True, y=True)
        self.distance_12_plot_widget.setFixedHeight(200)  # Set to 200 pixels
        
        # Create distance 1-2 plot item
        self.distance_12_plot_item = pg.PlotDataItem(pen=pg.mkPen(color='orange', width=2), name='Distance 1-2')
        self.distance_12_plot_widget.addItem(self.distance_12_plot_item)
        
        # Create current position marker
        self.distance_12_current_pos = pg.ScatterPlotItem(
            [], [], 
            pen=None, 
            symbol='o', 
            size=8, 
            brush='black'
        )
        self.distance_12_plot_widget.addItem(self.distance_12_current_pos)
        
        # Initialize distance 1-2 plot with empty data
        self.distance_12_plot_item.setData([], [])
        
        distance_12_layout.addWidget(self.distance_12_plot_widget)
        left_layout.addWidget(distance_12_group)
        
        left_layout.addStretch()  # Push controls to top
        
        # Add left panel to main layout
        layout.addWidget(left_panel)
        
        # Right panel for pyqtgraph
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        
        # PyQtGraph plot widget for stage view
        self.plot_widget = pg.PlotWidget(parent=right_panel)
        self.plot_widget.setBackground('w')  # White background
        self.plot_widget.setLabel('left', 'Stage Y')
        self.plot_widget.setLabel('bottom', 'Stage X')
        self.plot_widget.setTitle('Stage Position with Images')
        self.plot_widget.showGrid(x=True, y=True)
        self.plot_widget.setAspectLocked()
        
        # Store the ViewBox reference and configure it
        self.view_box = self.plot_widget.getViewBox()
        self.view_box.setMouseMode(pg.ViewBox.PanMode)  # Enable panning by default
        
        # Disable pyqtgraph's default menu and buttons
        self.plot_widget.setMenuEnabled(False)
        self.plot_widget.hideButtons()
        
        # Enable mouse controls for zoom/pan
        self.plot_widget.setMouseEnabled(x=True, y=True)
        
        # Create and store the image item that will be reused
        self.image_item = pg.ImageItem()
        self.plot_widget.addItem(self.image_item)
        
        right_layout.addWidget(self.plot_widget)
        layout.addWidget(right_panel)  # Add right panel to main layout
        
        # Status bar
        self.statusBar().showMessage('Ready - Use mouse to zoom/pan')
        
    def setup_keyboard_shortcuts(self):
        # Enable key events
        self.setFocusPolicy(Qt.StrongFocus)
        
    def keyPressEvent(self, event):
        if event.key() == Qt.Key_N:
            self.previous_frame()
        elif event.key() == Qt.Key_M:
            self.next_frame()
        elif event.key() == Qt.Key_Left:
            self.previous_frame()
        elif event.key() == Qt.Key_Right:
            self.next_frame()
        elif event.key() == Qt.Key_Space:
            self.toggle_play()
        elif event.key() == Qt.Key_F1:
            self.previous_frame()
        elif event.key() == Qt.Key_F2:
            self.next_frame()
        elif event.key() == Qt.Key_F3:
            self.previous_frame_multiple(10)
        elif event.key() == Qt.Key_F4:
            self.next_frame_multiple(10)
        elif event.key() == Qt.Key_F5:
            self.previous_frame_multiple(100)
        elif event.key() == Qt.Key_F6:
            self.next_frame_multiple(100)
        # Add explicit zoom controls
        elif event.key() == Qt.Key_Plus or event.key() == Qt.Key_Equal:  # Zoom in
            self.zoom(1.2)
        elif event.key() == Qt.Key_Minus:  # Zoom out
            self.zoom(1/1.2)
        elif event.key() == Qt.Key_T:  # Toggle tracking points
            self.toggle_tracking_points()
        else:
            super().keyPressEvent(event)
    
    def load_image(self, filepath):
        """Load and cache an image"""
        if filepath in self.image_cache:
            return self.image_cache[filepath]
        
        try:
            # Load image with PIL
            pil_image = Image.open(filepath)
            
            # Convert to RGB if necessary
            if pil_image.mode != 'RGB':
                pil_image = pil_image.convert('RGB')
            
            # Convert to numpy array (no resizing)
            img_array = np.array(pil_image)
            
            # Cache the image
            self.image_cache[filepath] = img_array
            return img_array
            
        except Exception as e:
            print(f"Error loading image {filepath}: {e}")
            return None
    
    def auto_load_default_files(self):
        """Automatically load the provided H5 file and images directory"""
        # Load H5 file if provided
        if self.h5_file_path and os.path.exists(self.h5_file_path):
            try:
                with h5py.File(self.h5_file_path, 'r') as f:
                    self.stage_x = f['stage_loc_x'][...]
                    self.stage_y = f['stage_loc_y'][...]
                    self.times = f['time'][...]
                    self.temperature = f['temperature1_real'][...]  # Load temperature data
                    
                self.file_label.setText(f"H5: {os.path.basename(self.h5_file_path)}")
                self.update_controls()
                self.statusBar().showMessage(f'Auto-loaded H5 file with {len(self.times)} time points')
                
            except Exception as e:
                self.statusBar().showMessage(f'Failed to auto-load H5 file: {str(e)}')
        else:
            if self.h5_file_path:
                self.statusBar().showMessage(f'H5 file not found: {self.h5_file_path}')
            else:
                self.statusBar().showMessage('No H5 file provided')
        
        # Load images directory if provided
        if self.images_folder_path and os.path.exists(self.images_folder_path):
            try:
                # Get all BMP files
                bmp_files = [f for f in os.listdir(self.images_folder_path) if f.endswith('.bmp')]
                
                if bmp_files:
                    # Parse filenames and extract timestamps
                    data = []
                    for filename in bmp_files:
                        match = re.match(r'Image_(\d+)_(\d{6})-(\d{6})_(\d+)\.bmp', filename)
                        if match:
                            index = int(match.group(1))
                            date_str = match.group(2)  # 250618
                            time_str = match.group(3)  # 163556
                            file_id = match.group(4)   # 259889818
                            
                            # Parse date and time
                            date_obj = datetime.strptime(f"20{date_str[:2]}-{date_str[2:4]}-{date_str[4:6]} {time_str[:2]}:{time_str[2:4]}:{time_str[4:6]}", "%Y-%m-%d %H:%M:%S")
                            unix_time = date_obj.timestamp()
                            
                            data.append({
                                'index': index,
                                'filename': filename,
                                'filepath': os.path.join(self.images_folder_path, filename),
                                'unix_time': unix_time
                            })
                    
                    if data:
                        # Create DataFrame and sort
                        self.image_df = pd.DataFrame(data)
                        self.image_df = self.image_df.sort_values('unix_time').reset_index(drop=True)
                        
                        # Interpolate milliseconds for files from same second
                        final_data = []
                        for unix_time, group in self.image_df.groupby('unix_time'):
                            if len(group) == 1:
                                final_data.append(group.iloc[0].to_dict())
                            else:
                                group_sorted = group.sort_values('index')
                                for i, (_, row) in enumerate(group_sorted.iterrows()):
                                    row_dict = row.to_dict()
                                    row_dict['unix_time'] = unix_time + (i / len(group))
                                    final_data.append(row_dict)
                        
                        self.image_df = pd.DataFrame(final_data).sort_values('unix_time').reset_index(drop=True)
                        
                        current_label = self.file_label.text()
                        self.file_label.setText(f"{current_label} | Images: {len(self.image_df)} files from {os.path.basename(self.images_folder_path)}")
                        self.statusBar().showMessage(f'Auto-loaded {len(self.image_df)} images')
                        
                        # Update display if both files are loaded
                        if self.times is not None:
                            self.update_display()
                    else:
                        self.statusBar().showMessage('No valid BMP files found in provided directory')
                else:
                    self.statusBar().showMessage('No BMP files found in provided directory')
                    
            except Exception as e:
                self.statusBar().showMessage(f'Failed to auto-load images: {str(e)}')
        else:
            if self.images_folder_path:
                self.statusBar().showMessage(f'Images directory not found: {self.images_folder_path}')
            else:
                self.statusBar().showMessage('No images directory provided')
        
        # Load tracking data
        self.load_tracking_data()
            
    def load_tracking_data(self):
        """Load tracking data from the discovered tracking H5 file"""
        if self.tracking_file_path and os.path.exists(self.tracking_file_path):
            try:
                with h5py.File(self.tracking_file_path, 'r') as f:
                    self.occupancy_matrix = f['track_occupancy'][:]
                    self.tracks_matrix = f['tracks'][:]
                
                self.statusBar().showMessage(f'Loaded tracking data: {self.tracks_matrix.shape[0]} tracks, {self.tracks_matrix.shape[1]} timepoints')
                
                # Calculate complete midpoint trace history efficiently first
                self.calculate_efficient_midpoint_trace()
                
                # Calculate velocity for all frames using the complete purple point history
                self.calculate_all_velocities()
                
                # Calculate distance between first and third points
                self.calculate_point_distances()
                
                # Calculate distance between first and second points
                self.calculate_point_distances_12()
                
            except Exception as e:
                self.statusBar().showMessage(f'Failed to load tracking data: {str(e)}')
        else:
            if self.tracking_file_path:
                self.statusBar().showMessage(f'Tracking data file not found: {self.tracking_file_path}')
            else:
                self.statusBar().showMessage('No tracking data file discovered')
    
    def calculate_efficient_midpoint_trace(self):
        """Calculate complete midpoint trace history efficiently without loading images"""
        if self.tracks_matrix is None or self.image_df is None:
            return
        
        self.midpoint_x = []
        self.midpoint_y = []
        self.midpoint_times = []
        
        print("Calculating efficient midpoint trace history...")
        
        # Get actual image dimensions from the first image for accurate transformation
        first_img_row = self.image_df.iloc[0]
        first_img_array = self.load_image(first_img_row['filepath'])
        if first_img_array is not None:
            actual_img_width = first_img_array.shape[1]  # Width
            actual_img_height = first_img_array.shape[0]  # Height
            print(f"Using actual image dimensions: {actual_img_width}x{actual_img_height}")
        else:
            # Fallback to approximate dimensions
            actual_img_width = 1000
            actual_img_height = 750
            print("Using approximate image dimensions")
        
        # Import tqdm for progress bar
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False
            print("tqdm not available, showing progress without bar")
        
        # Calculate midpoint for each frame
        frame_range = range(len(self.times))
        if use_tqdm:
            frame_range = tqdm(frame_range, desc="Calculating purple trace")
        
        for frame_idx in frame_range:
            try:
                # Find the corresponding image for this frame
                current_time = self.times[frame_idx]
                nearby_images = self.image_df[
                    (self.image_df['unix_time'] >= current_time - self.time_tolerance) &
                    (self.image_df['unix_time'] <= current_time + self.time_tolerance)
                ]
                
                if len(nearby_images) > 0:
                    nearby_images = nearby_images.copy()  # Avoid SettingWithCopyWarning
                    nearby_images['time_diff'] = abs(nearby_images['unix_time'] - current_time)
                    closest_image = nearby_images.nsmallest(1, 'time_diff').iloc[0]
                    img_row = closest_image
                    image_index = img_row['index']
                    
                    if image_index < self.tracks_matrix.shape[3]:
                        frame_tracks = self.tracks_matrix[0, :, :, image_index]
                        track_x_coords = frame_tracks[0, :]
                        track_y_coords = frame_tracks[1, :]
                        
                        valid_timepoints = ~(np.isnan(track_x_coords) | np.isnan(track_y_coords))
                        
                        if np.any(valid_timepoints):
                            valid_x = track_x_coords[valid_timepoints]
                            valid_y = track_y_coords[valid_timepoints]
                            
                            # Check if we have points 0 and 1 (red and blue)
                            if len(valid_x) >= 2:
                                # Get points 0 and 1 (red and blue)
                                point0_x, point0_y = valid_x[0], valid_y[0]  # Red point
                                point1_x, point1_y = valid_x[1], valid_y[1]  # Blue point
                                
                                # If there are only 2 points, interpolate purple point from previous frame
                                if len(valid_x) == 2 and len(self.midpoint_x) > 0:
                                    # Use the previous purple point position
                                    prev_mid_x_stage = self.midpoint_x[-1]
                                    prev_mid_y_stage = self.midpoint_y[-1]
                                    
                                    # Get current stage position
                                    current_x = self.stage_x[frame_idx]
                                    current_y = self.stage_y[frame_idx]
                                    
                                    # Use actual image dimensions for accurate transformation
                                    img_width_stage_units = self.scale_factor
                                    img_height_stage_units = img_width_stage_units * (actual_img_height / actual_img_width)
                                    
                                    # Transform the interpolated purple point to current stage position
                                    # This maintains the relative position from the previous frame
                                    mid_x_stage = prev_mid_x_stage
                                    mid_y_stage = prev_mid_y_stage
                                else:
                                    # Calculate midpoint normally
                                    mid_x = (point0_x + point1_x) / 2
                                    mid_y = (point0_y + point1_y) / 2
                                    
                                    # Get current stage position
                                    current_x = self.stage_x[frame_idx]
                                    current_y = self.stage_y[frame_idx]
                                    
                                    # Use actual image dimensions for accurate transformation
                                    img_width_stage_units = self.scale_factor
                                    img_height_stage_units = img_width_stage_units * (actual_img_height / actual_img_width)
                                    
                                    # Normalize to [0,1] range using actual image dimensions
                                    mid_x_norm = mid_x / actual_img_width
                                    mid_y_norm = mid_y / actual_img_height
                                    
                                    # Scale to stage units and position relative to image center
                                    mid_x_stage = current_x - img_width_stage_units/2 + mid_x_norm * img_width_stage_units
                                    mid_y_stage = current_y - img_height_stage_units/2 + mid_y_norm * img_height_stage_units
                                
                                self.midpoint_x.append(mid_x_stage)
                                self.midpoint_y.append(mid_y_stage)
                                self.midpoint_times.append(frame_idx)
                    
            except Exception as e:
                print(f"Error calculating midpoint for frame {frame_idx}: {e}")
                continue
        
        print(f"Calculated efficient midpoint trace for {len(self.midpoint_x)} frames")
        self.statusBar().showMessage(f'Calculated efficient midpoint trace for {len(self.midpoint_x)} frames')
    
    def calculate_all_velocities(self):
        """Calculate velocity by dotting velocity vector with directional line segment (blue to red)"""
        if self.tracks_matrix is None or self.image_df is None or not hasattr(self, 'midpoint_x') or len(self.midpoint_x) < 2:
            return
        
        self.velocity_data = []
        self.velocity_times = []
        
        print("Calculating velocity using dot product with directional line segment...")
        
        # Import tqdm for progress bar
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False
            print("tqdm not available, showing progress without bar")
        
        # Calculate velocity for each frame using the complete midpoint trace
        trace_range = range(len(self.midpoint_times) - 1)  # -1 because we need pairs of consecutive frames
        if use_tqdm:
            trace_range = tqdm(trace_range, desc="Calculating velocity")
        
        for i in trace_range:
            frame_idx = self.midpoint_times[i]
            next_frame_idx = self.midpoint_times[i + 1]
            
            # Get current and next purple point positions
            current_x = self.midpoint_x[i]
            current_y = self.midpoint_y[i]
            next_x = self.midpoint_x[i + 1]
            next_y = self.midpoint_y[i + 1]
            
            # Calculate velocity vector (displacement)
            dx = next_x - current_x
            dy = next_y - current_y
            #print('dx,dy',str(np.round(dx,3)),str(np.round(dy,3)))
            # Get the directional line segment for this frame (blue to red)
            current_time = self.times[frame_idx]
            nearby_images = self.image_df[
                (self.image_df['unix_time'] >= current_time - self.time_tolerance) &
                (self.image_df['unix_time'] <= current_time + self.time_tolerance)
            ]
            
            if len(nearby_images) > 0:
                nearby_images = nearby_images.copy()
                nearby_images['time_diff'] = abs(nearby_images['unix_time'] - current_time)
                closest_image = nearby_images.nsmallest(1, 'time_diff').iloc[0]
                img_row = closest_image
                image_index = img_row['index']
                
                if image_index < self.tracks_matrix.shape[3]:
                    frame_tracks = self.tracks_matrix[0, :, :, image_index]
                    track_x_coords = frame_tracks[0, :]
                    track_y_coords = frame_tracks[1, :]
                    
                    valid_timepoints = ~(np.isnan(track_x_coords) | np.isnan(track_y_coords))
                    
                    if np.any(valid_timepoints):
                        valid_x = track_x_coords[valid_timepoints]
                        valid_y = track_y_coords[valid_timepoints]
                        
                        # Check if we have points 0 and 1 (red and blue)
                        if len(valid_x) >= 2:
                            # Get red and blue points in image coordinates
                            red_x_img, red_y_img = valid_x[0], valid_y[0]  # Red point (point 0)
                            blue_x_img, blue_y_img = valid_x[1], valid_y[1]  # Blue point (point 1)
                            
                            # Transform red and blue points to stage coordinates using actual image dimensions
                            current_x_stage = self.stage_x[frame_idx]
                            current_y_stage = self.stage_y[frame_idx]
                            
                            # Get actual image dimensions for accurate transformation
                            img_row = self.image_df.iloc[0]  # Use first image for dimensions
                            img_array = self.load_image(img_row['filepath'])
                            if img_array is not None:
                                actual_img_width = img_array.shape[1]  # Width
                                actual_img_height = img_array.shape[0]  # Height
                            else:
                                # Fallback to approximate dimensions
                                actual_img_width = 1296
                                actual_img_height = 972
                            
                            # Use the same transformation as the purple point
                            img_width_stage_units = self.scale_factor
                            img_height_stage_units = img_width_stage_units * (actual_img_height / actual_img_width)
                            
                            # Transform red point to stage coordinates
                            red_x_norm = red_x_img / actual_img_width
                            red_y_norm = red_y_img / actual_img_height
                            red_x_stage = current_x_stage - img_width_stage_units/2 + red_x_norm * img_width_stage_units
                            red_y_stage = current_y_stage - img_height_stage_units/2 + red_y_norm * img_height_stage_units
                            
                            # Transform blue point to stage coordinates
                            blue_x_norm = blue_x_img / actual_img_width
                            blue_y_norm = blue_y_img / actual_img_height
                            blue_x_stage = current_x_stage - img_width_stage_units/2 + blue_x_norm * img_width_stage_units
                            blue_y_stage = current_y_stage - img_height_stage_units/2 + blue_y_norm * img_height_stage_units
                            
                            # Calculate directional line segment (blue to red)
                            line_segment_x = red_x_stage - blue_x_stage  # Direction from blue to red
                            line_segment_y = red_y_stage - blue_y_stage
                            #print('line_segment_x,line_segment_y',str(np.round(line_segment_x,3)),str(np.round(line_segment_y,3)))
                            
                            # Calculate dot product: velocity vector · line segment (no normalization)

                            line_segment_magnitude = np.sqrt(line_segment_x**2 + line_segment_y**2)
                            line_segment_x = line_segment_x / line_segment_magnitude
                            line_segment_y = line_segment_y / line_segment_magnitude
                            velocity = dx * line_segment_x + dy * line_segment_y
                            # Scale velocity to make it more readable
                            velocity = velocity
                        else:
                            # Fallback to zero if we don't have both points
                            velocity = 0.0
                    else:
                        # Fallback to zero if no valid tracking points
                        velocity = 0.0
                else:
                    # Fallback to zero if frame out of range
                    velocity = 0.0
            else:
                # Fallback to zero if no image found
                velocity = 0.0
            
            self.velocity_data.append(velocity)
            self.velocity_times.append(frame_idx)
        
        print(f"Calculated directional velocity for {len(self.velocity_data)} frames")
        print(f"Velocity data range: {min(self.velocity_data):.3f} to {max(self.velocity_data):.3f}")
        self.statusBar().showMessage(f'Calculated directional velocity for {len(self.velocity_data)} frames')
        
        # Remove outliers from velocity data
        if len(self.velocity_data) > 0:
            self.remove_velocity_outliers()
            # Smooth the velocity data
            self.smooth_velocity_data()
            # Interpolate velocity data for all frames
            self.interpolate_velocity_data()
    
    def smooth_velocity_data(self):
        """Smooth velocity data using a moving average filter"""
        if len(self.velocity_data) < 3:
            return  # Need at least 3 points for smoothing
        
        # Convert to numpy array
        velocities = np.array(self.velocity_data)
        times = np.array(self.velocity_times)
        
        # Use a moving average with window size 9 (increased from 5 for smoother data)
        window_size = 9
        if len(velocities) < window_size:
            window_size = len(velocities)
        
        # Apply moving average smoothing
        smoothed_velocities = np.convolve(velocities, np.ones(window_size)/window_size, mode='same')
        
        # Update the data
        self.velocity_data = smoothed_velocities.tolist()
        
        print(f"Smoothed velocity data with {window_size}-point moving average")
        print(f"Smoothed velocity range: {np.min(self.velocity_data):.3f} to {np.max(self.velocity_data):.3f}")
    
    def remove_velocity_outliers(self):
        """Remove outliers from velocity data using statistical methods"""
        if len(self.velocity_data) < 3:
            return  # Need at least 3 points for outlier detection
        
        # Convert to numpy array for easier manipulation
        velocities = np.array(self.velocity_data)
        times = np.array(self.velocity_times)
        
        # Method 1: Remove points beyond 3 standard deviations from the mean
        mean_vel = np.mean(velocities)
        std_vel = np.std(velocities)
        threshold = 3 * std_vel
        
        # Find indices of non-outlier points
        non_outlier_indices = np.abs(velocities - mean_vel) <= threshold
        
        # Apply filter
        self.velocity_data = velocities[non_outlier_indices].tolist()
        self.velocity_times = times[non_outlier_indices].tolist()
        
        removed_count = len(velocities) - len(self.velocity_data)
        if removed_count > 0:
            print(f"Removed {removed_count} velocity outliers")
            print(f"Velocity range: {np.min(self.velocity_data):.3f} to {np.max(self.velocity_data):.3f}")
            print(f"Mean velocity: {np.mean(self.velocity_data):.3f}")
            print(f"Median velocity: {np.median(self.velocity_data):.3f}")
    
    def interpolate_velocity_data(self):
        """Interpolate velocity data for all frames to ensure smooth updates"""
        if len(self.velocity_data) == 0 or len(self.velocity_times) == 0:
            return
        
        print("Interpolating velocity data for all frames...")
        
        # Create interpolated velocity data for all frames
        self.interpolated_velocity_data = []
        
        # For each frame in the original time series
        for frame_idx in range(len(self.times)):
            if frame_idx in self.velocity_times:
                # Use the actual calculated velocity
                idx = self.velocity_times.index(frame_idx)
                self.interpolated_velocity_data.append(self.velocity_data[idx])
            else:
                # Find the nearest velocity data points for interpolation
                if frame_idx < min(self.velocity_times):
                    # Before first velocity data point - use first value
                    self.interpolated_velocity_data.append(self.velocity_data[0])
                elif frame_idx > max(self.velocity_times):
                    # After last velocity data point - use last value
                    self.interpolated_velocity_data.append(self.velocity_data[-1])
                else:
                    # Find the two nearest velocity data points
                    prev_idx = None
                    next_idx = None
                    
                    for i, vel_time in enumerate(self.velocity_times):
                        if vel_time < frame_idx:
                            prev_idx = i
                        elif vel_time > frame_idx:
                            next_idx = i
                            break
                    
                    if prev_idx is not None and next_idx is not None:
                        # Linear interpolation
                        prev_time = self.velocity_times[prev_idx]
                        next_time = self.velocity_times[next_idx]
                        prev_vel = self.velocity_data[prev_idx]
                        next_vel = self.velocity_data[next_idx]
                        
                        # Calculate interpolation weight
                        weight = (frame_idx - prev_time) / (next_time - prev_time)
                        interpolated_vel = prev_vel + weight * (next_vel - prev_vel)
                        self.interpolated_velocity_data.append(interpolated_vel)
                    else:
                        # Fallback to nearest value
                        if prev_idx is not None:
                            self.interpolated_velocity_data.append(self.velocity_data[prev_idx])
                        else:
                            self.interpolated_velocity_data.append(self.velocity_data[next_idx])
        
        print(f"Interpolated velocity data for {len(self.interpolated_velocity_data)} frames")
        print(f"Interpolated velocity range: {min(self.interpolated_velocity_data):.3f} to {max(self.interpolated_velocity_data):.3f}")
    
    def image_to_stage_coordinates(self, img_x, img_y, img_center_x, img_center_y, img_width_stage_units, img_height_stage_units, img_shape):
        """Transform image coordinates to stage coordinates using the same transform as the image"""
        # The image transform is applied in this order:
        # 1. tr.translate(-img_gray.shape[0]/2, -img_gray.shape[1]/2) - Center at origin
        # 2. tr.scale(scale_x, scale_y) - Scale with vertical flip
        # 3. tr.rotate(90) - Rotate 90 degrees
        # 4. tr.translate(img_x, img_y) - Move to final position
        
        # We need to apply the same transform to go from image coords to stage coords
        
        # Step 1: Start with image coordinates
        x, y = img_x, img_y
        
        # Step 2: Center at origin (same as image transform step 1)
        x -= img_shape[0] / 2  # Note: swapped dimensions
        y -= img_shape[1] / 2
        
        # Step 3: Apply scaling (same as image transform step 2)
        scale_x = img_height_stage_units / img_shape[0]  # Note: swapped dimensions
        scale_y = -img_width_stage_units / img_shape[1]   # Note: negative to flip vertically
        x *= scale_x
        y *= scale_y
        
        # Step 4: Apply rotation (same as image transform step 3)
        # 90 degree rotation: (x, y) -> (-y, x)
        x_rot = -y
        y_rot = x
        x, y = x_rot, y_rot
        
        # Step 5: Move to final position (same as image transform step 4)
        x += img_center_x
        y += img_center_y
        
        return x, y
            
    def load_h5_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Select H5 File", "", "HDF5 Files (*.h5 *.hdf5)")
        if file_path:
            try:
                with h5py.File(file_path, 'r') as f:
                    self.stage_x = f['stage_loc_x'][...]
                    self.stage_y = f['stage_loc_y'][...]
                    self.times = f['time'][...]
                    
                self.file_label.setText(f"H5: {os.path.basename(file_path)}")
                self.update_controls()
                self.statusBar().showMessage(f'Loaded H5 file with {len(self.times)} time points')
                
                # Update display if images are also loaded
                if self.image_df is not None:
                    self.update_display()
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load H5 file: {str(e)}")
                
    def load_images_directory(self):
        dir_path = QFileDialog.getExistingDirectory(self, "Select Images Directory")
        if dir_path:
            try:
                # Get all BMP files
                bmp_files = [f for f in os.listdir(dir_path) if f.endswith('.bmp')]
                
                # Parse filenames and extract timestamps
                data = []
                for filename in bmp_files:
                    match = re.match(r'Image_(\d+)_(\d{6})-(\d{6})_(\d+)\.bmp', filename)
                    if match:
                        index = int(match.group(1))
                        date_str = match.group(2)  # 250618
                        time_str = match.group(3)  # 163556
                        file_id = match.group(4)   # 259889818
                        
                        # Parse date and time
                        date_obj = datetime.strptime(f"20{date_str[:2]}-{date_str[2:4]}-{date_str[4:6]} {time_str[:2]}:{time_str[2:4]}:{time_str[4:6]}", "%Y-%m-%d %H:%M:%S")
                        unix_time = date_obj.timestamp()
                        
                        data.append({
                            'index': index,
                            'filename': filename,
                            'filepath': os.path.join(dir_path, filename),
                            'unix_time': unix_time
                        })
                
                # Create DataFrame and sort
                self.image_df = pd.DataFrame(data)
                self.image_df = self.image_df.sort_values('unix_time').reset_index(drop=True)
                
                # Interpolate milliseconds for files from same second
                final_data = []
                for unix_time, group in self.image_df.groupby('unix_time'):
                    if len(group) == 1:
                        final_data.append(group.iloc[0].to_dict())
                    else:
                        group_sorted = group.sort_values('index')
                        for i, (_, row) in enumerate(group_sorted.iterrows()):
                            row_dict = row.to_dict()
                            row_dict['unix_time'] = unix_time + (i / len(group))
                            final_data.append(row_dict)
                
                self.image_df = pd.DataFrame(final_data).sort_values('unix_time').reset_index(drop=True)
                
                current_label = self.file_label.text()
                self.file_label.setText(f"{current_label} | Images: {len(self.image_df)} files from {os.path.basename(dir_path)}")
                self.statusBar().showMessage(f'Loaded {len(self.image_df)} images')
                
                # Update display if H5 file is also loaded
                if self.times is not None:
                    self.update_display()
                
            except Exception as e:
                QMessageBox.critical(self, "Error", f"Failed to load images: {str(e)}")
                
    def update_controls(self):
        if self.times is not None:
            self.time_slider.setMaximum(len(self.times) - 1)
            self.frame_spinbox.setMaximum(len(self.times) - 1)
            
    def on_time_changed(self, value):
        self.current_frame = value
        self.frame_spinbox.setValue(value)
        self.update_display()
        
    def on_frame_changed(self, value):
        self.current_frame = value
        self.time_slider.setValue(value)
        self.update_display()
        
    def on_scale_changed(self, value):
        self.scale_factor = value  # Slider value directly represents scale factor (100-1000)
        self.scale_label.setText(f"{self.scale_factor:.1f}")
        self.update_display()
        
    def previous_frame(self):
        if self.times is not None and self.current_frame > 0:
            self.current_frame -= 1
            self.time_slider.setValue(self.current_frame)
            
    def next_frame(self):
        if self.times is not None and self.current_frame < len(self.times) - 1:
            self.current_frame += 1
            self.time_slider.setValue(self.current_frame)
            
    def toggle_play(self):
        # Placeholder for play/pause functionality
        pass
        
    def update_display(self):
        if self.times is None or self.stage_x is None or self.stage_y is None:
            return
            
        # Store current view state before any changes
        if not self.initial_limits_set:
            # Calculate initial plot boundaries
            x_range = max(self.stage_x) - min(self.stage_x)
            y_range = max(self.stage_y) - min(self.stage_y)
            padding = max(x_range, y_range) * 0.1
            
            x_min = min(self.stage_x) - padding
            x_max = max(self.stage_x) + padding
            y_min = min(self.stage_y) - padding
            y_max = max(self.stage_y) + padding
            
            # Set initial view state
            self.view_box.setRange(xRange=(x_min, x_max), yRange=(y_min, y_max))
            self.initial_limits_set = True
            # Store the initial view state
            self.view_state = self.view_box.getState()
        else:
            # Store current view state
            self.view_state = self.view_box.getState()
        
        # Remove all items except the image item
        for item in self.plot_widget.items():
            if item is not self.image_item:
                self.plot_widget.removeItem(item)
        
        # Plot current position (middle layer)
        current_x = self.stage_x[self.current_frame]
        current_y = self.stage_y[self.current_frame]
        current_time = self.times[self.current_frame]
        
        # Find and display images near current time (background layer)
        if self.image_df is not None:
            # Find images within time tolerance of current time
            nearby_images = self.image_df[
                (self.image_df['unix_time'] >= current_time - self.time_tolerance) &
                (self.image_df['unix_time'] <= current_time + self.time_tolerance)
            ].copy()
            
            # Only show one image per time step - take the first one
            if len(nearby_images) > 0:
                # Find the image with the smallest time difference
                nearby_images = nearby_images.copy()  # Avoid SettingWithCopyWarning
                nearby_images['time_diff'] = abs(nearby_images['unix_time'] - current_time)
                closest_image = nearby_images.nsmallest(1, 'time_diff').iloc[0]
                img_row = closest_image
                image_index = img_row['index']
                
                img_array = self.load_image(img_row['filepath'])
                
                if img_array is not None:
                    # Calculate image position and size in stage coordinates
                    img_x = current_x
                    img_y = current_y
                    img_width_stage_units = self.scale_factor
                    img_height_stage_units = img_width_stage_units * (img_array.shape[0] / img_array.shape[1])
                    
                    # Calculate the extent for image placement
                    x_min_img = img_x - img_width_stage_units / 2
                    x_max_img = img_x + img_width_stage_units / 2
                    y_min_img = img_y - img_height_stage_units / 2
                    y_max_img = img_y + img_height_stage_units / 2
                    
                    # Convert image to grayscale if needed
                    if len(img_array.shape) == 3:
                        img_gray = np.mean(img_array, axis=2).astype(np.uint8)
                    else:
                        img_gray = img_array
                    
                    # Set the image with proper transform
                    self.image_item.setImage(img_gray)
                    
                    # Calculate scale factors - swap x and y and make y negative to flip vertically
                    scale_x = img_height_stage_units / img_gray.shape[0]  # Note: swapped dimensions
                    scale_y = -img_width_stage_units / img_gray.shape[1]   # Note: negative to flip vertically
                    
                    # Create transform that:
                    # 1. Centers image at origin (translate by -width/2, -height/2)
                    # 2. Scales to stage units (with vertical flip)
                    # 3. Rotates 90 degrees
                    # 4. Moves to final position
                    tr = QTransform()
                    tr.translate(img_x, img_y)  # Move to final position
                    tr.rotate(90)  # Rotate 90 degrees
                    tr.scale(scale_x, scale_y)  # Scale to stage units with vertical flip
                    tr.translate(-img_gray.shape[0]/2, -img_gray.shape[1]/2)  # Center at origin (note: swapped dimensions)
                    
                    self.image_item.setTransform(tr)
                    
                    # Add image index as text
                    text_item = pg.TextItem(text=f"Img {img_row['index']}", anchor=(0.5, 0), color='black')
                    text_item.setPos(img_x, img_y + img_height_stage_units/2 + 0.1)
                    self.plot_widget.addItem(text_item)
                    
                    # Display tracking points if available
                    if self.show_tracking_points and self.tracks_matrix is not None and self.occupancy_matrix is not None:
                        # Use the image index to get the corresponding tracking data
                        # Data structure: tracks_matrix shape (1, 2, 3, 8000) - (tracks, coords, timepoints, frames)
                        if image_index < self.tracks_matrix.shape[3]:  # Check against last dimension (frames)
                            active_tracks = []
                            
                            # Get all track coordinates for this image index
                            # tracks_matrix[0, :, :, image_index] gives us all coordinates for all timepoints at this image
                            try:
                                frame_tracks = self.tracks_matrix[0, :, :, image_index]  # Shape: (2, 3)
                                
                                # Get x and y coordinates for all timepoints at this image
                                track_x_coords = frame_tracks[0, :]  # x coordinates for all timepoints
                                track_y_coords = frame_tracks[1, :]  # y coordinates for all timepoints
                                
                                # Find which timepoints are active (not NaN) at this image
                                valid_timepoints = ~(np.isnan(track_x_coords) | np.isnan(track_y_coords))
                                
                                if np.any(valid_timepoints):
                                    valid_x = track_x_coords[valid_timepoints]
                                    valid_y = track_y_coords[valid_timepoints]
                                    
                                    # Transform each valid coordinate to match the displayed image
                                    for i in range(len(valid_x)):
                                        # Get original image coordinates
                                        x, y = valid_x[i], valid_y[i]
                                        
                                        # Scale coordinates to match the displayed image size
                                        # The image is displayed with width = img_width_stage_units and height = img_height_stage_units
                                        # So we need to scale from image pixel coordinates to stage units
                                        
                                        # Normalize to [0,1] range
                                        x_norm = x / img_gray.shape[1]  # img_gray.shape[1] is width
                                        y_norm = y / img_gray.shape[0]  # img_gray.shape[0] is height
                                        
                                        # Scale to stage units and position relative to image center
                                        # No Y-axis flip
                                        x_stage = img_x - img_width_stage_units/2 + x_norm * img_width_stage_units
                                        y_stage = img_y - img_height_stage_units/2 + y_norm * img_height_stage_units
                                        
                                        active_tracks.append((x_stage, y_stage, i))  # Include index for color
                                    
                                    # Plot all active tracking points with different colors
                                    if active_tracks:
                                        track_x = [pos[0] for pos in active_tracks]
                                        track_y = [pos[1] for pos in active_tracks]
                                        track_indices = [pos[2] for pos in active_tracks]
                                        
                                        # Create a color map for consistent colors
                                        colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 'olive', 'cyan']
                                        
                                        # Plot each point with its own color
                                        for i, (x, y, idx) in enumerate(active_tracks):
                                            color = colors[idx % len(colors)]  # Use consistent color based on index
                                            tracking_point = pg.ScatterPlotItem(
                                                [x], [y],
                                                pen=None,
                                                symbol='o',
                                                size=8,
                                                brush=color,
                                                alpha=0.7
                                            )
                                            self.plot_widget.addItem(tracking_point)
                                        
                                        # Add purple midpoint between red and blue points
                                        red_point = None
                                        blue_point = None
                                        for i, (x, y, idx) in enumerate(active_tracks):
                                            if idx == 0:  # Red point
                                                red_point = (x, y)
                                            elif idx == 1:  # Blue point
                                                blue_point = (x, y)
                                        
                                        if red_point is not None and blue_point is not None:
                                            # Calculate midpoint
                                            mid_x = (red_point[0] + blue_point[0]) / 2
                                            mid_y = (red_point[1] + blue_point[1]) / 2
                                            
                                            # Plot purple midpoint
                                            midpoint_point = pg.ScatterPlotItem(
                                                [mid_x], [mid_y],
                                                pen=None,
                                                symbol='o',
                                                size=10,
                                                brush='purple',
                                                alpha=0.8
                                            )
                                            self.plot_widget.addItem(midpoint_point)
                                        
                                        # Add line segments between consecutive points (1-2, 2-3, etc.)
                                        if len(active_tracks) >= 2:
                                            for i in range(len(active_tracks) - 1):
                                                x1, y1, _ = active_tracks[i]
                                                x2, y2, _ = active_tracks[i + 1]
                                                
                                                # Use a dark color for the connecting lines
                                                line = pg.PlotDataItem(
                                                    [x1, x2], [y1, y2],
                                                    pen=pg.mkPen(color='darkgray', width=2, alpha=0.8)
                                                )
                                                self.plot_widget.addItem(line)
                            except Exception as e:
                                print(f"Error processing tracking points: {e}")
                        else:
                            print(f"Debug: Frame {self.current_frame} out of range for tracks matrix (max: {self.tracks_matrix.shape[3]})")
                    else:
                        print(f"Debug: Tracking points disabled or data not loaded. show_tracking_points={self.show_tracking_points}, tracks_matrix={self.tracks_matrix is not None}, occupancy_matrix={self.occupancy_matrix is not None}")
        
        # Plot stage trajectory (top layer)
        trajectory = pg.PlotDataItem(
            self.stage_x, 
            self.stage_y, 
            pen=pg.mkPen(color='blue', width=1)
        )
        self.plot_widget.addItem(trajectory)
        
        # Plot midpoint trace (between red and blue points) - complete history
        if hasattr(self, 'midpoint_x') and len(self.midpoint_x) > 1:
            # Find how much of the trace to show (up to current frame)
            trace_indices = []
            for i, trace_frame in enumerate(self.midpoint_times):
                if trace_frame <= self.current_frame:
                    trace_indices.append(i)
            
            if trace_indices:
                # Get the trace data up to current frame
                current_trace_x = [self.midpoint_x[i] for i in trace_indices]
                current_trace_y = [self.midpoint_y[i] for i in trace_indices]
                
                midpoint_trace = pg.PlotDataItem(
                    current_trace_x, 
                    current_trace_y, 
                    pen=pg.mkPen(color='purple', width=2)
                )
                self.plot_widget.addItem(midpoint_trace)
                
                # Add a label for the trace
                trace_label = pg.TextItem(text="Midpoint Trace (0-1)", anchor=(0, 0), color='purple')
                if len(current_trace_x) > 0:
                    trace_label.setPos(current_trace_x[0], current_trace_y[0])
                    self.plot_widget.addItem(trace_label)
        
        # Plot current position point
        current_pos = pg.ScatterPlotItem(
            [current_x], 
            [current_y], 
            pen=None, 
            symbol='o', 
            size=10, 
            brush='black'  # Changed to black
        )
        self.plot_widget.addItem(current_pos)
        
        # Update labels
        self.time_label.setText(f"Time: {datetime.fromtimestamp(current_time).strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Update temperature and velocity plots
        if self.temperature is not None:
            try:
                # Plot temperature data using frame indices
                frames = np.arange(len(self.temperature))
                if hasattr(self, 'temp_plot_item') and self.temp_plot_item is not None:
                    self.temp_plot_item.setData(frames, self.temperature)
                    
                # Update current position marker
                if self.current_frame < len(self.temperature):
                    current_temp = self.temperature[self.current_frame]
                    if hasattr(self, 'temp_current_pos') and self.temp_current_pos is not None:
                        self.temp_current_pos.setData([self.current_frame], [current_temp])
                    
                    # Update temperature label
                    self.pos_label.setText(f"Position: ({current_x:.3f}, {current_y:.3f}) | Temp: {current_temp:.2f}°C")
            except Exception as e:
                print(f"Error updating temperature plot: {e}")
        
        # Update velocity plot
        if hasattr(self, 'velocity_data') and len(self.velocity_data) > 0:
            try:
                # Plot velocity data using frame indices (same as temperature)
                frames = np.arange(len(self.temperature)) if self.temperature is not None else np.arange(len(self.velocity_data))
                if hasattr(self, 'vel_plot_item') and self.vel_plot_item is not None:
                    # Use interpolated velocity data for all frames
                    if hasattr(self, 'interpolated_velocity_data') and len(self.interpolated_velocity_data) > 0:
                        # Scale velocity data to match temperature range for dual-axis display
                        if self.temperature is not None:
                            temp_min, temp_max = 19.4, 20.6  # Fixed temperature range
                            
                            # Scale velocity to temperature range with amplification for visibility
                            vel_min = min(self.interpolated_velocity_data)
                            vel_max = max(self.interpolated_velocity_data)
                            vel_range = vel_max - vel_min
                            temp_range = temp_max - temp_min
                            if vel_range > 0:
                                # Amplify velocity for better visibility (multiply by 10)
                                amplified_velocity = [v * 10 for v in self.interpolated_velocity_data]
                                amp_vel_min = min(amplified_velocity)
                                amp_vel_max = max(amplified_velocity)
                                amp_vel_range = amp_vel_max - amp_vel_min
                                
                                scaled_velocity = [(v - amp_vel_min) / amp_vel_range * temp_range + temp_min for v in amplified_velocity]
                                self.vel_plot_item.setData(frames, scaled_velocity)
                            else:
                                # If velocity range is zero, create a flat line at middle of temperature range
                                flat_velocity = [temp_min + temp_range/2] * len(self.interpolated_velocity_data)
                                self.vel_plot_item.setData(frames, flat_velocity)
                        else:
                            self.vel_plot_item.setData(frames, self.interpolated_velocity_data)
                    
                # Update current velocity marker using interpolated data
                if hasattr(self, 'interpolated_velocity_data') and len(self.interpolated_velocity_data) > self.current_frame:
                    current_vel = self.interpolated_velocity_data[self.current_frame]
                    if hasattr(self, 'vel_current_pos') and self.vel_current_pos is not None:
                        # Scale the current velocity marker to match the plot
                        if self.temperature is not None:
                            temp_min, temp_max = 19.4, 20.6  # Fixed temperature range
                            vel_min, vel_max = min(self.interpolated_velocity_data), max(self.interpolated_velocity_data)
                            vel_range = vel_max - vel_min
                            temp_range = temp_max - temp_min
                            if vel_range > 0:
                                # Use same amplification as the plot
                                amplified_current_vel = current_vel * 10
                                amp_vel_min = min([v * 10 for v in self.interpolated_velocity_data])
                                amp_vel_max = max([v * 10 for v in self.interpolated_velocity_data])
                                amp_vel_range = amp_vel_max - amp_vel_min
                                scaled_current_vel = (amplified_current_vel - amp_vel_min) / amp_vel_range * temp_range + temp_min
                                self.vel_current_pos.setData([self.current_frame], [scaled_current_vel])
                            else:
                                # Flat line case
                                flat_vel = temp_min + temp_range/2
                                self.vel_current_pos.setData([self.current_frame], [flat_vel])
                        else:
                            self.vel_current_pos.setData([self.current_frame], [current_vel])
                    
                    # Update position label to include velocity
                    current_label = self.pos_label.text()
                    self.pos_label.setText(f"{current_label} | Vel: {current_vel:.2f}")
            except Exception as e:
                print(f"Error updating velocity plot: {e}")
        
        # Update distance plot
        if hasattr(self, 'interpolated_distance_data') and len(self.interpolated_distance_data) > 0:
            try:
                # Plot distance data using frame indices
                frames = np.arange(len(self.interpolated_distance_data))
                if hasattr(self, 'distance_plot_item') and self.distance_plot_item is not None:
                    self.distance_plot_item.setData(frames, self.interpolated_distance_data)
                
                # Update current distance marker
                if self.current_frame < len(self.interpolated_distance_data):
                    current_dist = self.interpolated_distance_data[self.current_frame]
                    if hasattr(self, 'distance_current_pos') and self.distance_current_pos is not None:
                        self.distance_current_pos.setData([self.current_frame], [current_dist])
                    
                    # Update position label to include distance
                    current_label = self.pos_label.text()
                    self.pos_label.setText(f"{current_label} | Dist: {current_dist:.1f}")
            except Exception as e:
                print(f"Error updating distance plot: {e}")
        
        # Update distance 1-2 plot
        if hasattr(self, 'interpolated_distance_12_data') and len(self.interpolated_distance_12_data) > 0:
            try:
                # Plot distance 1-2 data using frame indices
                frames = np.arange(len(self.interpolated_distance_12_data))
                if hasattr(self, 'distance_12_plot_item') and self.distance_12_plot_item is not None:
                    self.distance_12_plot_item.setData(frames, self.interpolated_distance_12_data)
                
                # Update current distance 1-2 marker
                if self.current_frame < len(self.interpolated_distance_12_data):
                    current_dist_12 = self.interpolated_distance_12_data[self.current_frame]
                    if hasattr(self, 'distance_12_current_pos') and self.distance_12_current_pos is not None:
                        self.distance_12_current_pos.setData([self.current_frame], [current_dist_12])
                # Do not update the position label with Dist12
            except Exception as e:
                print(f"Error updating distance 1-2 plot: {e}")
        
        # Set appropriate Y-axis ranges for dual-axis plot
        if hasattr(self, 'combined_plot_widget') and self.combined_plot_widget is not None:
            try:
                # Set temperature Y-axis range (left axis) to fixed range
                temp_min = 19.4
                temp_max = 20.6
                temp_padding = (temp_max - temp_min) * 0.1
                self.combined_plot_widget.setYRange(temp_min - temp_padding, temp_max + temp_padding)
                
                # Set velocity Y-axis range (right axis) to show actual velocity values
                if hasattr(self, 'interpolated_velocity_data') and len(self.interpolated_velocity_data) > 0:
                    # Use the original velocity data range (not amplified) for the right Y-axis
                    vel_min = min(self.interpolated_velocity_data)
                    vel_max = max(self.interpolated_velocity_data)
                    vel_padding = (vel_max - vel_min) * 0.1
                    self.vel_axis.setRange(vel_min - vel_padding, vel_max + vel_padding)
                elif hasattr(self, 'velocity_data') and len(self.velocity_data) > 0:
                    vel_min = min(self.velocity_data)
                    vel_max = max(self.velocity_data)
                    vel_padding = (vel_max - vel_min) * 0.1
                    self.vel_axis.setRange(vel_min - vel_padding, vel_max + vel_padding)
                
            except Exception as e:
                print(f"Error setting Y-axis ranges: {e}")
        
        # Restore the view state
        if self.view_state is not None:
            self.view_box.setState(self.view_state)
        
        self.plot_widget.setTitle(f'Stage Position with Images - Frame {self.current_frame}')
        
        self.plot_widget.replot()

    def previous_frame_multiple(self, frames):
        """Go back multiple frames"""
        if self.times is not None:
            self.current_frame = max(0, self.current_frame - frames)
            self.time_slider.setValue(self.current_frame)
    
    def next_frame_multiple(self, frames):
        """Go forward multiple frames"""
        if self.times is not None:
            self.current_frame = min(len(self.times) - 1, self.current_frame + frames)
            self.time_slider.setValue(self.current_frame)

    def zoom(self, factor):
        """Zoom the view by the given factor"""
        # Get current view range
        view_range = self.view_box.viewRange()
        x_min, x_max = view_range[0]
        y_min, y_max = view_range[1]
        
        # Calculate center point
        center_x = (x_min + x_max) / 2
        center_y = (y_min + y_max) / 2
        
        # Calculate new width and height
        width = (x_max - x_min) / factor
        height = (y_max - y_min) / factor
        
        # Set new range centered on current center
        self.view_box.setRange(
            xRange=(center_x - width/2, center_x + width/2),
            yRange=(center_y - height/2, center_y + height/2)
        )

    def toggle_tracking_points(self):
        self.show_tracking_points = not self.show_tracking_points
        if self.show_tracking_points:
            self.tracking_toggle_btn.setText("Hide Tracking Points (T)")
        else:
            self.tracking_toggle_btn.setText("Show Tracking Points (T)")
        self.update_display()
    
    def closeEvent(self, event):
        """Clean up plot items when closing the GUI"""
        try:
            # Clear plot items to prevent C++ object deletion errors
            if hasattr(self, 'temp_plot_item'):
                self.temp_plot_item = None
            if hasattr(self, 'temp_current_pos'):
                self.temp_current_pos = None
            if hasattr(self, 'vel_plot_item'):
                self.vel_plot_item = None
            if hasattr(self, 'vel_current_pos'):
                self.vel_current_pos = None
            if hasattr(self, 'distance_plot_item'):
                self.distance_plot_item = None
            if hasattr(self, 'distance_current_pos'):
                self.distance_current_pos = None
            if hasattr(self, 'image_item'):
                self.image_item = None
            if hasattr(self, 'combined_plot_widget'):
                self.combined_plot_widget = None
            if hasattr(self, 'distance_plot_widget'):
                self.distance_plot_widget = None
            if hasattr(self, 'distance_12_plot_item'):
                self.distance_12_plot_item = None
            if hasattr(self, 'distance_12_current_pos'):
                self.distance_12_current_pos = None
        except Exception as e:
            print(f"Error during cleanup: {e}")
        
        event.accept()

    def discover_files(self):
        """Auto-discover the required files from the data folder"""
        if not self.data_folder_path or not os.path.exists(self.data_folder_path):
            print(f"Data folder not found: {self.data_folder_path}")
            return
        
        print(f"Discovering files in: {self.data_folder_path}")
        
        # Find H5 file starting with '2025'
        h5_files = [f for f in os.listdir(self.data_folder_path) if f.startswith('2025') and f.endswith('.h5')]
        if h5_files:
            self.h5_file_path = os.path.join(self.data_folder_path, h5_files[0])
            print(f"Found H5 file: {self.h5_file_path}")
        else:
            print("No H5 file starting with '2025' found")
        
        # Find tracking file starting with 'labels'
        label_files = [f for f in os.listdir(self.data_folder_path) if f.endswith('.analysis.h5')]
        if label_files:
            self.tracking_file_path = os.path.join(self.data_folder_path, label_files[0])
            print(f"Found tracking file: {self.tracking_file_path}")
        else:
            print("No tracking file starting with 'labels' found")
        
        # Find images directory from the only subfolder
        subfolders = [f for f in os.listdir(self.data_folder_path) if os.path.isdir(os.path.join(self.data_folder_path, f))]
        if len(subfolders) == 1:
            self.images_folder_path = os.path.join(self.data_folder_path, subfolders[0])
            print(f"Found images folder: {self.images_folder_path}")
        elif len(subfolders) > 1:
            print(f"Multiple subfolders found, using first one: {subfolders[0]}")
            self.images_folder_path = os.path.join(self.data_folder_path, subfolders[0])
        else:
            print("No subfolder found for images")
        
        # Summary
        print(f"File discovery complete:")
        print(f"  H5 file: {self.h5_file_path}")
        print(f"  Images folder: {self.images_folder_path}")
        print(f"  Tracking file: {self.tracking_file_path}")

    def calculate_point_distances(self):
        """Calculate distance between first and third tracking points"""
        if self.tracks_matrix is None or self.image_df is None:
            return
        
        self.distance_data = []
        self.distance_times = []
        
        print("Calculating distance between first and third tracking points...")
        
        # Import tqdm for progress bar
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False
            print("tqdm not available, showing progress without bar")
        
        # Calculate distance for each frame
        frame_range = range(len(self.times))
        if use_tqdm:
            frame_range = tqdm(frame_range, desc="Calculating distances")
        
        for frame_idx in frame_range:
            try:
                # Find the corresponding image for this frame
                current_time = self.times[frame_idx]
                nearby_images = self.image_df[
                    (self.image_df['unix_time'] >= current_time - self.time_tolerance) &
                    (self.image_df['unix_time'] <= current_time + self.time_tolerance)
                ]
                
                if len(nearby_images) > 0:
                    nearby_images = nearby_images.copy()
                    nearby_images['time_diff'] = abs(nearby_images['unix_time'] - current_time)
                    closest_image = nearby_images.nsmallest(1, 'time_diff').iloc[0]
                    img_row = closest_image
                    image_index = img_row['index']
                    
                    if image_index < self.tracks_matrix.shape[3]:
                        frame_tracks = self.tracks_matrix[0, :, :, image_index]
                        track_x_coords = frame_tracks[0, :]
                        track_y_coords = frame_tracks[1, :]
                        
                        valid_timepoints = ~(np.isnan(track_x_coords) | np.isnan(track_y_coords))
                        
                        if np.any(valid_timepoints):
                            valid_x = track_x_coords[valid_timepoints]
                            valid_y = track_y_coords[valid_timepoints]
                            
                            # Check if we have at least 3 points (first, second, and third)
                            if len(valid_x) >= 3:
                                # Get first and third points (indices 0 and 2)
                                point1_x, point1_y = valid_x[0], valid_y[0]  # First point (red)
                                point3_x, point3_y = valid_x[2], valid_y[2]  # Third point
                                
                                # Transform points to stage coordinates
                                current_x_stage = self.stage_x[frame_idx]
                                current_y_stage = self.stage_y[frame_idx]
                                
                                # Get actual image dimensions for accurate transformation
                                img_row = self.image_df.iloc[0]
                                img_array = self.load_image(img_row['filepath'])
                                if img_array is not None:
                                    actual_img_width = img_array.shape[1]
                                    actual_img_height = img_array.shape[0]
                                else:
                                    actual_img_width = 1296
                                    actual_img_height = 972
                                
                                # Use the same transformation as other points
                                img_width_stage_units = self.scale_factor
                                img_height_stage_units = img_width_stage_units * (actual_img_height / actual_img_width)
                                
                                # Transform first point to stage coordinates
                                point1_x_norm = point1_x / actual_img_width
                                point1_y_norm = point1_y / actual_img_height
                                point1_x_stage = current_x_stage - img_width_stage_units/2 + point1_x_norm * img_width_stage_units
                                point1_y_stage = current_y_stage - img_height_stage_units/2 + point1_y_norm * img_height_stage_units
                                
                                # Transform third point to stage coordinates
                                point3_x_norm = point3_x / actual_img_width
                                point3_y_norm = point3_y / actual_img_height
                                point3_x_stage = current_x_stage - img_width_stage_units/2 + point3_x_norm * img_width_stage_units
                                point3_y_stage = current_y_stage - img_height_stage_units/2 + point3_y_norm * img_height_stage_units
                                
                                # Calculate distance between first and third points
                                distance = np.sqrt((point3_x_stage - point1_x_stage)**2 + (point3_y_stage - point1_y_stage)**2)
                                
                                self.distance_data.append(distance)
                                self.distance_times.append(frame_idx)
                            else:
                                # If we don't have 3 points, use the previous distance or 0
                                if len(self.distance_data) > 0:
                                    self.distance_data.append(self.distance_data[-1])
                                else:
                                    self.distance_data.append(0.0)
                                self.distance_times.append(frame_idx)
                        else:
                            # No valid tracking points
                            if len(self.distance_data) > 0:
                                self.distance_data.append(self.distance_data[-1])
                            else:
                                self.distance_data.append(0.0)
                            self.distance_times.append(frame_idx)
                    else:
                        # Frame out of range
                        if len(self.distance_data) > 0:
                            self.distance_data.append(self.distance_data[-1])
                        else:
                            self.distance_data.append(0.0)
                        self.distance_times.append(frame_idx)
                else:
                    # No image found
                    if len(self.distance_data) > 0:
                        self.distance_data.append(self.distance_data[-1])
                    else:
                        self.distance_data.append(0.0)
                    self.distance_times.append(frame_idx)
                    
            except Exception as e:
                print(f"Error calculating distance for frame {frame_idx}: {e}")
                # Use previous distance or 0
                if len(self.distance_data) > 0:
                    self.distance_data.append(self.distance_data[-1])
                else:
                    self.distance_data.append(0.0)
                self.distance_times.append(frame_idx)
        
        print(f"Calculated distance for {len(self.distance_data)} frames")
        print(f"Distance range: {min(self.distance_data):.3f} to {max(self.distance_data):.3f}")
        self.statusBar().showMessage(f'Calculated distance for {len(self.distance_data)} frames')
        
        # Interpolate distance data for all frames
        self.interpolate_distance_data()

    def interpolate_distance_data(self):
        """Interpolate distance data for all frames to ensure smooth updates"""
        if len(self.distance_data) == 0 or len(self.distance_times) == 0:
            return
        
        print("Interpolating distance data for all frames...")
        
        # Create interpolated distance data for all frames
        self.interpolated_distance_data = []
        
        # For each frame in the original time series
        for frame_idx in range(len(self.times)):
            if frame_idx in self.distance_times:
                # Use the actual calculated distance
                idx = self.distance_times.index(frame_idx)
                self.interpolated_distance_data.append(self.distance_data[idx])
            else:
                # Find the nearest distance data points for interpolation
                if frame_idx < min(self.distance_times):
                    # Before first distance data point - use first value
                    self.interpolated_distance_data.append(self.distance_data[0])
                elif frame_idx > max(self.distance_times):
                    # After last distance data point - use last value
                    self.interpolated_distance_data.append(self.distance_data[-1])
                else:
                    # Find the two nearest distance data points
                    prev_idx = None
                    next_idx = None
                    
                    for i, dist_time in enumerate(self.distance_times):
                        if dist_time < frame_idx:
                            prev_idx = i
                        elif dist_time > frame_idx:
                            next_idx = i
                            break
                    
                    if prev_idx is not None and next_idx is not None:
                        # Linear interpolation
                        prev_time = self.distance_times[prev_idx]
                        next_time = self.distance_times[next_idx]
                        prev_dist = self.distance_data[prev_idx]
                        next_dist = self.distance_data[next_idx]
                        
                        # Calculate interpolation weight
                        weight = (frame_idx - prev_time) / (next_time - prev_time)
                        interpolated_dist = prev_dist + weight * (next_dist - prev_dist)
                        self.interpolated_distance_data.append(interpolated_dist)
                    else:
                        # Fallback to nearest value
                        if prev_idx is not None:
                            self.interpolated_distance_data.append(self.distance_data[prev_idx])
                        else:
                            self.interpolated_distance_data.append(self.distance_data[next_idx])
        
        print(f"Interpolated distance data for {len(self.interpolated_distance_data)} frames")
        print(f"Interpolated distance range: {min(self.interpolated_distance_data):.3f} to {max(self.interpolated_distance_data):.3f}")
    
    def calculate_point_distances_12(self):
        """Calculate distance between first and second tracking points"""
        if self.tracks_matrix is None or self.image_df is None:
            return
        
        self.distance_12_data = []
        self.distance_12_times = []
        
        print("Calculating distance between first and second tracking points...")
        
        # Import tqdm for progress bar
        try:
            from tqdm import tqdm
            use_tqdm = True
        except ImportError:
            use_tqdm = False
            print("tqdm not available, showing progress without bar")
        
        # Calculate distance for each frame
        frame_range = range(len(self.times))
        if use_tqdm:
            frame_range = tqdm(frame_range, desc="Calculating distances 1-2")
        
        for frame_idx in frame_range:
            try:
                # Find the corresponding image for this frame
                current_time = self.times[frame_idx]
                nearby_images = self.image_df[
                    (self.image_df['unix_time'] >= current_time - self.time_tolerance) &
                    (self.image_df['unix_time'] <= current_time + self.time_tolerance)
                ]
                
                if len(nearby_images) > 0:
                    nearby_images = nearby_images.copy()
                    nearby_images['time_diff'] = abs(nearby_images['unix_time'] - current_time)
                    closest_image = nearby_images.nsmallest(1, 'time_diff').iloc[0]
                    img_row = closest_image
                    image_index = img_row['index']
                    
                    if image_index < self.tracks_matrix.shape[3]:
                        frame_tracks = self.tracks_matrix[0, :, :, image_index]
                        track_x_coords = frame_tracks[0, :]
                        track_y_coords = frame_tracks[1, :]
                        
                        valid_timepoints = ~(np.isnan(track_x_coords) | np.isnan(track_y_coords))
                        
                        if np.any(valid_timepoints):
                            valid_x = track_x_coords[valid_timepoints]
                            valid_y = track_y_coords[valid_timepoints]
                            
                            # Check if we have at least 2 points (first and second)
                            if len(valid_x) >= 2:
                                # Get first and second points (indices 0 and 1)
                                point1_x, point1_y = valid_x[0], valid_y[0]  # First point (red)
                                point2_x, point2_y = valid_x[1], valid_y[1]  # Second point (blue)
                                
                                # Transform points to stage coordinates
                                current_x_stage = self.stage_x[frame_idx]
                                current_y_stage = self.stage_y[frame_idx]
                                
                                # Get actual image dimensions for accurate transformation
                                img_row = self.image_df.iloc[0]
                                img_array = self.load_image(img_row['filepath'])
                                if img_array is not None:
                                    actual_img_width = img_array.shape[1]
                                    actual_img_height = img_array.shape[0]
                                else:
                                    actual_img_width = 1296
                                    actual_img_height = 972
                                
                                # Use the same transformation as other points
                                img_width_stage_units = self.scale_factor
                                img_height_stage_units = img_width_stage_units * (actual_img_height / actual_img_width)
                                
                                # Transform first point to stage coordinates
                                point1_x_norm = point1_x / actual_img_width
                                point1_y_norm = point1_y / actual_img_height
                                point1_x_stage = current_x_stage - img_width_stage_units/2 + point1_x_norm * img_width_stage_units
                                point1_y_stage = current_y_stage - img_height_stage_units/2 + point1_y_norm * img_height_stage_units
                                
                                # Transform second point to stage coordinates
                                point2_x_norm = point2_x / actual_img_width
                                point2_y_norm = point2_y / actual_img_height
                                point2_x_stage = current_x_stage - img_width_stage_units/2 + point2_x_norm * img_width_stage_units
                                point2_y_stage = current_y_stage - img_height_stage_units/2 + point2_y_norm * img_height_stage_units
                                
                                # Calculate distance between first and second points
                                distance = np.sqrt((point2_x_stage - point1_x_stage)**2 + (point2_y_stage - point1_y_stage)**2)
                                
                                self.distance_12_data.append(distance)
                                self.distance_12_times.append(frame_idx)
                            else:
                                # If we don't have 2 points, use the previous distance or 0
                                if len(self.distance_12_data) > 0:
                                    self.distance_12_data.append(self.distance_12_data[-1])
                                else:
                                    self.distance_12_data.append(0.0)
                                self.distance_12_times.append(frame_idx)
                        else:
                            # No valid tracking points
                            if len(self.distance_12_data) > 0:
                                self.distance_12_data.append(self.distance_12_data[-1])
                            else:
                                self.distance_12_data.append(0.0)
                            self.distance_12_times.append(frame_idx)
                    else:
                        # Frame out of range
                        if len(self.distance_12_data) > 0:
                            self.distance_12_data.append(self.distance_12_data[-1])
                        else:
                            self.distance_12_data.append(0.0)
                        self.distance_12_times.append(frame_idx)
                else:
                    # No image found
                    if len(self.distance_12_data) > 0:
                        self.distance_12_data.append(self.distance_12_data[-1])
                    else:
                        self.distance_12_data.append(0.0)
                    self.distance_12_times.append(frame_idx)
                    
            except Exception as e:
                print(f"Error calculating distance 1-2 for frame {frame_idx}: {e}")
                # Use previous distance or 0
                if len(self.distance_12_data) > 0:
                    self.distance_12_data.append(self.distance_12_data[-1])
                else:
                    self.distance_12_data.append(0.0)
                self.distance_12_times.append(frame_idx)
        
        print(f"Calculated distance 1-2 for {len(self.distance_12_data)} frames")
        print(f"Distance 1-2 range: {min(self.distance_12_data):.3f} to {max(self.distance_12_data):.3f}")
        self.statusBar().showMessage(f'Calculated distance 1-2 for {len(self.distance_12_data)} frames')
        
        # Interpolate distance 1-2 data for all frames
        self.interpolate_distance_12_data()
    
    def interpolate_distance_12_data(self):
        """Interpolate distance 1-2 data for all frames to ensure smooth updates"""
        if len(self.distance_12_data) == 0 or len(self.distance_12_times) == 0:
            return
        
        print("Interpolating distance 1-2 data for all frames...")
        
        # Create interpolated distance 1-2 data for all frames
        self.interpolated_distance_12_data = []
        
        # For each frame in the original time series
        for frame_idx in range(len(self.times)):
            if frame_idx in self.distance_12_times:
                # Use the actual calculated distance
                idx = self.distance_12_times.index(frame_idx)
                self.interpolated_distance_12_data.append(self.distance_12_data[idx])
            else:
                # Find the nearest distance data points for interpolation
                if frame_idx < min(self.distance_12_times):
                    # Before first distance data point - use first value
                    self.interpolated_distance_12_data.append(self.distance_12_data[0])
                elif frame_idx > max(self.distance_12_times):
                    # After last distance data point - use last value
                    self.interpolated_distance_12_data.append(self.distance_12_data[-1])
                else:
                    # Find the two nearest distance data points
                    prev_idx = None
                    next_idx = None
                    
                    for i, dist_time in enumerate(self.distance_12_times):
                        if dist_time < frame_idx:
                            prev_idx = i
                        elif dist_time > frame_idx:
                            next_idx = i
                            break
                    
                    if prev_idx is not None and next_idx is not None:
                        # Linear interpolation
                        prev_time = self.distance_12_times[prev_idx]
                        next_time = self.distance_12_times[next_idx]
                        prev_dist = self.distance_12_data[prev_idx]
                        next_dist = self.distance_12_data[next_idx]
                        
                        # Calculate interpolation weight
                        weight = (frame_idx - prev_time) / (next_time - prev_time)
                        interpolated_dist = prev_dist + weight * (next_dist - prev_dist)
                        self.interpolated_distance_12_data.append(interpolated_dist)
                    else:
                        # Fallback to nearest value
                        if prev_idx is not None:
                            self.interpolated_distance_12_data.append(self.distance_12_data[prev_idx])
                        else:
                            self.interpolated_distance_12_data.append(self.distance_12_data[next_idx])
        
        print(f"Interpolated distance 1-2 data for {len(self.interpolated_distance_12_data)} frames")
        print(f"Interpolated distance 1-2 range: {min(self.interpolated_distance_12_data):.3f} to {max(self.interpolated_distance_12_data):.3f}")

def main():
    # Parse command-line arguments
    parser = argparse.ArgumentParser(description='Stage Image Viewer for worm tracking data')
    parser.add_argument('data_folder', help='Path to the folder containing H5 file, images, and tracking data')
    
    args = parser.parse_args()
    
    # Create the QApplication instance
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    
    # Create and show the main window with provided file paths
    window = StageImageViewer(data_folder_path=args.data_folder)
    window.show()
    
    # Start the event loop
    sys.exit(app.exec_())

if __name__ == '__main__':
    main() 