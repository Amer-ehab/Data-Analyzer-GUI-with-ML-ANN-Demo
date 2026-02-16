# Professional Data Analyzer GUI with ML & ANN Demo
# Author: Amer Ehab AMER (عامر)
# Description: This script provides a Tkinter-based GUI for data analysis, machine learning (classification, regression, clustering), and an ANN demo on MNIST digits.
# All code sections are commented for clarity and maintainability.

import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score, mean_squared_error, mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense
from keras.utils import to_categorical
from PIL import Image

# --- Utility: Update model options based on selected data type ---
def update_model_options(*args):
    """Update the model selection menu based on the chosen data type."""
    global model_menu, model_var, controls_frame
    dtype = data_type_var.get()
    # Remove old OptionMenu if it exists
    if model_menu is not None:
        model_menu.destroy()
    if dtype == "Classification":
        model_var.set("SVM")
        model_menu = tk.OptionMenu(controls_frame, model_var, "SVM", "KNN")
    elif dtype == "Clustering":
        model_var.set("KMeans")
        model_menu = tk.OptionMenu(controls_frame, model_var, "KMeans")
    elif dtype == "Regression":
        model_var.set("Linear Regression")
        model_menu = tk.OptionMenu(controls_frame, model_var, "Linear Regression", "Decision Tree Regressor", "Random Forest Regressor")
    model_menu.config(font=FONT_ENTRY, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge")
    model_menu.grid(row=1, column=1, padx=5, pady=5)

# --- Global variables for file and widgets ---
selected_file = None
# List to keep track of dynamically created widgets for easy cleanup/reset
dynamic_widgets = []

# --- Utility: Add widget to dynamic list for later cleanup ---
def add_dynamic_widget(widget):
    """Register a widget for later destruction/reset."""
    global dynamic_widgets
    dynamic_widgets.append(widget)
    return widget

# --- File upload dialog for CSV files ---
def upload_csv():
    """Open a file dialog to select a CSV file and store its path."""
    global selected_file
    file_path = filedialog.askopenfilename(
        filetypes=[("CSV files", "*.csv")],
        title="Select CSV file"
    )
    if file_path:
        selected_file = file_path
        messagebox.showinfo("File Selected", f"Selected file:\n{file_path}")

# --- GUI Style Constants ---
BG_COLOR = "#222831"      # Dark gray background
FG_COLOR = "#f5f6fa"      # Light foreground (text)
BTN_COLOR = "#30475e"     # Button background
BTN_TEXT = "#f5f6fa"      # Button text color
TITLE_COLOR = "#f5f6fa"   # Title text color
FONT_TITLE = ("Arial Black", 20, "bold")
FONT_LABEL = ("Arial", 13, "bold")
FONT_BTN = ("Arial", 13, "bold")
FONT_ENTRY = ("Arial", 12)

# --- Main Tkinter root window setup ---
root = tk.Tk()
root.title("Amer Ehab AMER FINAL_PROJECT")
root.geometry("500x600")
root.configure(bg=BG_COLOR)

# --- Notebook (Tabbed interface) ---
notebook = ttk.Notebook(root)
# Try to make notebook tabs more prominent
style = ttk.Style()
try:
    style.configure('TNotebook.Tab', font=("Arial", 15, "bold"))
except Exception:
    pass
notebook.pack(expand=1, fill='both')

# --- Tab 1: Data Analysis ---
data_frame = tk.Frame(notebook, bg=BG_COLOR)
notebook.add(data_frame, text="Data Analysis")

# --- Data Analysis Tab Content ---
# Title label
title_label = tk.Label(data_frame, text="Amer Ehab AMER FINAL_PROJECT", font=FONT_TITLE, fg=TITLE_COLOR, bg=BG_COLOR)
title_label.pack(pady=(15, 10))

# Upload button for CSV
upload_btn = tk.Button(data_frame, text="Upload", command=upload_csv, font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2")
upload_btn.pack(pady=25)

# Controls frame for data/model type selection
controls_frame = tk.Frame(data_frame, bg=BG_COLOR)
controls_frame.pack(pady=10)

# Data type selection (Classification, Clustering, Regression)
label_data_type = tk.Label(controls_frame, text="Data Type:", font=FONT_LABEL, fg=FG_COLOR, bg=BG_COLOR)
label_data_type.grid(row=0, column=0, padx=5, pady=5)
data_type_var = tk.StringVar(value="Classification")
data_type_menu = tk.OptionMenu(controls_frame, data_type_var, "Classification", "Clustering", "Regression")
data_type_menu.config(font=FONT_ENTRY, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge")
data_type_menu.grid(row=0, column=1, padx=5, pady=5)

# Model type selection (populated dynamically)
label_model = tk.Label(controls_frame, text="Model Type:", font=FONT_LABEL, fg=FG_COLOR, bg=BG_COLOR)
label_model.grid(row=1, column=0, padx=5, pady=5)
model_var = tk.StringVar(value="SVM")
# Initialize with a dummy value, let update_model_options fill the menu
model_menu = tk.OptionMenu(controls_frame, model_var, "")
model_menu.config(font=FONT_ENTRY, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge")
model_menu.grid(row=1, column=1, padx=5, pady=5)
data_type_var.trace_add('write', update_model_options)
update_model_options()

# Start button to begin analysis workflow
start_btn = tk.Button(data_frame, text="Start", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2")
start_btn.pack(pady=10)

# --- Progress Bar for long operations ---
progress = None

def show_progress():
    """Display and start the progress bar."""
    global progress
    if progress is not None:
        progress.destroy()
    progress = ttk.Progressbar(root, mode='indeterminate')
    progress.pack(side='bottom', fill='x', padx=10, pady=5)
    progress.start(10)
    root.update()

def hide_progress():
    """Stop and remove the progress bar."""
    global progress
    if progress is not None:
        progress.stop()
        progress.destroy()
        progress = None
        root.update()

# --- Data Preview Button and Functionality ---
preview_btn = None

def show_preview_button():
    """Show button to preview first 10 rows of loaded data."""
    global preview_btn
    if preview_btn is not None:
        preview_btn.destroy()
    preview_btn = add_dynamic_widget(tk.Button(data_frame, text="Preview Data", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=preview_data))
    preview_btn.pack(pady=10)

def preview_data():
    """Display a new window with the first 10 rows of the DataFrame."""
    global df
    if df is None or df.empty:
        messagebox.showerror("No Data", "No data loaded to preview.")
        return
    preview = df.head(10)
    preview_str = preview.to_string(index=False)
    preview_window = tk.Toplevel(root)
    preview_window.title("Data Preview (First 10 Rows)")
    text = tk.Text(preview_window, wrap="none", font=("Consolas", 10))
    text.insert("1.0", preview_str)
    text.config(state="disabled")
    text.pack(expand=True, fill="both")
    xscroll = tk.Scrollbar(preview_window, orient="horizontal", command=text.xview)
    xscroll.pack(side="bottom", fill="x")
    text.config(xscrollcommand=xscroll.set)
    yscroll = tk.Scrollbar(preview_window, orient="vertical", command=text.yview)
    yscroll.pack(side="right", fill="y")
    text.config(yscrollcommand=yscroll.set)

# --- Save Results Button and Functionality ---
save_btn = None

def show_save_button():
    """Show button to save DataFrame results to CSV."""
    global save_btn
    if save_btn is not None:
        save_btn.destroy()
    save_btn = add_dynamic_widget(tk.Button(data_frame, text="Save Results", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=save_results))
    save_btn.pack(pady=10)

def save_results():
    """Save the current DataFrame to a CSV file."""
    global df
    file_path = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")], title="Save Results As")
    if file_path:
        try:
            df.to_csv(file_path, index=False)
            messagebox.showinfo("Saved", f"Results saved to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Error saving file:\n{e}")

# --- Save Plot Button and Functionality ---
save_plot_btn = None

def show_save_plot_button():
    """Show button to save the latest matplotlib plot as PNG."""
    global save_plot_btn
    if save_plot_btn is not None:
        save_plot_btn.destroy()
    save_plot_btn = add_dynamic_widget(tk.Button(data_frame, text="Save Plot", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=save_plot))
    save_plot_btn.pack(pady=10)

def save_plot():
    """Save the current matplotlib plot to a PNG file."""
    file_path = filedialog.asksaveasfilename(defaultextension=".png", filetypes=[("PNG Image", "*.png")], title="Save Plot As")
    if file_path:
        try:
            plt.savefig(file_path, bbox_inches='tight')
            messagebox.showinfo("Saved", f"Plot saved to:\n{file_path}")
        except Exception as e:
            messagebox.showerror("Save Error", f"Error saving plot:\n{e}")

# --- Data Cleaning Utility ---
def clean_data():
    """Remove rows with missing values and convert object columns to numeric if possible."""
    global df
    before_rows = len(df)
    df = df.dropna()
    after_rows = len(df)
    for col in df.select_dtypes(include=['object']).columns:
        try:
            df[col] = pd.to_numeric(df[col])
        except Exception:
            pass
    cleaned_rows = before_rows - after_rows
    messagebox.showinfo("Data Cleaning", f"Data cleaned successfully!\nRows removed: {cleaned_rows}\nCurrent rows: {after_rows}")

# --- Main Logic Variables ---
df = None
# Target column selection for supervised learning
target_var = None
target_menu = None
target_label = None
split_btn = None
clusters_label = None
clusters_entry = None
X_train = X_test = y_train = y_test = None
train_btn = None

# --- Main workflow: Start process after file upload and type selection ---
def start_process():
    """Load CSV, clean data, and show next steps based on selected analysis type."""
    global df, target_var, target_menu, split_btn, target_label, clusters_label, clusters_entry
    if not selected_file:
        messagebox.showerror("Error", "Please upload a CSV file first. No file selected.")
        return
    try:
        df = pd.read_csv(selected_file)
        rows, cols = df.shape
        messagebox.showinfo("File Loaded", f"File loaded successfully!\nRows: {rows}\nColumns: {cols}")
        clean_data()
        # Remove old widgets if present
        if target_menu is not None:
            target_menu.destroy()
        if target_label is not None:
            target_label.destroy()
        if split_btn is not None:
            split_btn.destroy()
        if clusters_label is not None:
            clusters_label.pack_forget()
        if clusters_entry is not None:
            clusters_entry.pack_forget()
        # Show appropriate controls for each analysis type
        if data_type_var.get() == "Classification":
            target_label = add_dynamic_widget(tk.Label(data_frame, text="Select Target Column (Label):", font=FONT_LABEL, fg=FG_COLOR, bg=BG_COLOR))
            target_label.pack()
            target_var = tk.StringVar(value=df.columns[0])
            target_menu = add_dynamic_widget(tk.OptionMenu(data_frame, target_var, *df.columns))
            target_menu.config(font=FONT_ENTRY, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge")
            target_menu.pack()
            split_btn = add_dynamic_widget(tk.Button(data_frame, text="Split Data", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=split_data))
            split_btn.pack(pady=10)
        elif data_type_var.get() == "Regression":
            target_label = add_dynamic_widget(tk.Label(data_frame, text="Select Target Column for Regression:", font=FONT_LABEL, fg=FG_COLOR, bg=BG_COLOR))
            target_label.pack()
            target_var = tk.StringVar(value=df.columns[0])
            target_menu = add_dynamic_widget(tk.OptionMenu(data_frame, target_var, *df.columns))
            target_menu.config(font=FONT_ENTRY, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge")
            target_menu.pack()
            split_btn = add_dynamic_widget(tk.Button(data_frame, text="Split Data", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=split_data))
            split_btn.pack(pady=10)
        elif data_type_var.get() == "Clustering":
            split_btn = add_dynamic_widget(tk.Button(data_frame, text="Cluster Data", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=cluster_data))
            split_btn.pack(pady=10)
        show_preview_button()
    except Exception as e:
        messagebox.showerror("Read Error", f"Error reading file:\n{e}\n\nPlease make sure the file is a valid CSV and not open in another program.")

# Link start button to process
start_btn.config(command=start_process)

# --- Reset App Functionality ---
def reset_app():
    """Reset all variables and widgets to initial state."""
    global df, selected_file, X_train, X_test, y_train, y_test
    global target_var, target_menu, target_label, split_btn, clusters_label, clusters_entry, train_btn
    global preview_btn, save_btn, save_plot_btn, dynamic_widgets
    # Reset variables
    df = None
    selected_file = None
    X_train = X_test = y_train = y_test = None
    # Destroy dynamic widgets
    for widget in dynamic_widgets:
        try:
            widget.destroy()
        except Exception:
            pass
    dynamic_widgets = []
    # Reset OptionMenus to default
    data_type_var.set("Classification")
    model_var.set("SVM")
    update_model_options()
    # Hide progress bar if visible
    hide_progress()
    # Show info
    messagebox.showinfo("Reset", "Application has been reset to initial state.")

# --- Data Splitting for Supervised Learning ---
def split_data():
    """Split data into train/test sets and show next step (train button)."""
    global X_train, X_test, y_train, y_test, train_btn
    target_col = target_var.get()
    if target_col not in df.columns:
        messagebox.showerror("Error", f"Please select a valid target column. Available columns: {list(df.columns)}")
        return
    X = df.drop(columns=[target_col])
    y = df[target_col]
    # Automatically convert non-numeric columns to numeric using one-hot encoding
    X = pd.get_dummies(X)
    try:
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        messagebox.showinfo("Data Split", f"Data split successfully!\nTrain: {len(X_train)}\nTest: {len(X_test)}")
        if train_btn is not None:
            train_btn.destroy()
        if data_type_var.get() == "Regression":
            train_btn = add_dynamic_widget(tk.Button(data_frame, text="Train Model", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=train_regression))
        else:
            train_btn = add_dynamic_widget(tk.Button(data_frame, text="Train Model", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=train_model))
        train_btn.pack(pady=10)
    except Exception as e:
        messagebox.showerror("Split Error", f"Error splitting data:\n{e}\n\nCheck if your data contains only numeric values for features.")

# --- Model Training for Classification ---
def train_model():
    """Train selected classification model and display metrics and confusion matrix."""
    show_progress()
    try:
        model_type = model_var.get()
        if model_type == "SVM":
            model = SVC()
        elif model_type == "KNN":
            model = KNeighborsClassifier()
        elif model_type == "Decision Tree":
            model = DecisionTreeClassifier()
        elif model_type == "Random Forest":
            model = RandomForestClassifier()
        else:
            messagebox.showerror("Model Error", f"Unknown model type: {model_type}")
            hide_progress()
            return
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        acc = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        # Plot confusion matrix
        plt.figure(figsize=(6,5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
        plt.title('Confusion Matrix')
        plt.xlabel('Predicted')
        plt.ylabel('Actual')
        plt.tight_layout()
        plt.show()
        show_save_plot_button()
        metrics_text = (
            f"Precision: {precision:.3f}\n"
            f"Recall:    {recall:.3f}\n"
            f"F1 Score:  {f1:.3f}\n"
            f"Accuracy:  {acc:.3f}"
        )
        messagebox.showinfo("Model Metrics", metrics_text)
        show_save_button()
        hide_progress()
    except Exception as e:
        hide_progress()
        messagebox.showerror("Training Error", f"Error during model training or evaluation:\n{e}\n\nCheck if your data is suitable for classification and all features are numeric.")

# --- Model Training for Regression ---
def train_regression():
    """Train selected regression model and display metrics and scatter plot."""
    show_progress()
    try:
        model_type = model_var.get()
        if model_type == "Linear Regression":
            from sklearn.linear_model import LinearRegression
            model = LinearRegression()
        elif model_type == "Decision Tree Regressor":
            model = DecisionTreeRegressor()
        elif model_type == "Random Forest Regressor":
            model = RandomForestRegressor()
        else:
            messagebox.showerror("Model Error", f"Unknown regression model: {model_type}")
            hide_progress()
            return
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        # Plot actual vs predicted
        plt.figure(figsize=(6,5))
        plt.scatter(y_test, y_pred, c='blue', alpha=0.6)
        plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
        plt.xlabel('Actual')
        plt.ylabel('Predicted')
        plt.title(f'{model_type} Results')
        plt.tight_layout()
        plt.show()
        show_save_plot_button()
        metrics_text = (
            f"MSE: {mse:.3f}\n"
            f"MAE: {mae:.3f}\n"
            f"R2 Score: {r2:.3f}"
        )
        messagebox.showinfo("Regression Metrics", metrics_text)
        show_save_button()
        hide_progress()
    except Exception as e:
        hide_progress()
        messagebox.showerror("Regression Error", f"Error during regression:\n{e}\n\nCheck if your data is suitable for regression and all features are numeric.")

# --- Clustering (KMeans) and Visualization ---
def cluster_data():
    """Perform KMeans clustering, show elbow method, silhouette score, and cluster plot."""
    show_progress()
    try:
        X = df.select_dtypes(include=[np.number])
        if X.shape[1] < 2:
            messagebox.showerror("Clustering Error", "Need at least 2 numeric columns for clustering and visualization.")
            hide_progress()
            return
        # Elbow method for optimal k
        inertias = []
        K_range = range(2, min(11, len(X)))
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            kmeans.fit(X)
            inertias.append(kmeans.inertia_)
        plt.figure(figsize=(7,4))
        plt.plot(list(K_range), inertias, marker='o')
        plt.xlabel('Number of Clusters (k)')
        plt.ylabel('Inertia')
        plt.title('Elbow Method For Optimal k')
        plt.xticks(list(K_range))
        plt.grid(True)
        plt.tight_layout()
        plt.show()
        # Find best k using silhouette score
        best_score = -1
        best_k = 2
        best_clusters = None
        best_centroids = None
        for k in K_range:
            kmeans = KMeans(n_clusters=k, random_state=42)
            clusters = kmeans.fit_predict(X)
            score = silhouette_score(X, clusters)
            if score > best_score:
                best_score = score
                best_k = k
                best_clusters = clusters
                best_centroids = kmeans.cluster_centers_
        df['Cluster'] = best_clusters
        # Plot clusters (first two numeric columns)
        plt.figure(figsize=(7,6))
        scatter = plt.scatter(X.iloc[:,0], X.iloc[:,1], c=best_clusters, cmap='tab10', s=50, label='Samples')
        plt.xlabel(X.columns[0])
        plt.ylabel(X.columns[1])
        plt.title(f'KMeans Clustering Result (k={best_k})')
        plt.colorbar(scatter, label='Cluster')
        plt.scatter(best_centroids[:,0], best_centroids[:,1], c='red', marker='X', s=200, label='Centroids', edgecolor='black')
        plt.legend()
        plt.tight_layout()
        plt.show()
        # Show cluster counts and metrics
        unique, counts = np.unique(best_clusters, return_counts=True)
        cluster_counts = dict(zip(unique, counts))
        counts_text = '\n'.join([f"Cluster {k}: {v} samples" for k, v in cluster_counts.items()])
        msg = f"Best number of clusters: {best_k}\nSilhouette Score: {best_score:.3f}\n\n{counts_text}"
        messagebox.showinfo("Clustering Metrics", msg)
        show_save_plot_button()
        show_save_button()
        hide_progress()
    except Exception as e:
        hide_progress()
        messagebox.showerror("Clustering Error", f"Error during clustering:\n{e}\n\nCheck if your data contains enough numeric columns.")

# Place Reset button at the bottom of the main window, always visible
reset_btn = tk.Button(root, text="Reset", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT, activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge", cursor="hand2", command=reset_app)
reset_btn.pack(side="bottom", pady=10)

# --- Tab 2: ANN (MNIST) ---
class ANNMNISTFrame(tk.Frame):
    """A frame for demonstrating an Artificial Neural Network on the MNIST dataset."""
    def __init__(self, parent):
        super().__init__(parent, bg=BG_COLOR)
        self.ann_model = None
        self.mnist_trained = False
        self.build_ui()

    def build_ui(self):
        # Match Data Analysis tab style: no border, same fonts/colors/padding
        title = tk.Label(self, text="ANN MNIST Demo", font=FONT_TITLE, fg=TITLE_COLOR, bg=BG_COLOR)
        title.pack(pady=(15, 10))
        self.train_btn = tk.Button(self, text="Train ANN on MNIST", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT,
                                   activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge",
                                   cursor="hand2", command=self.train_ann_on_mnist)
        self.train_btn.pack(pady=25)
        self.predict_btn = tk.Button(self, text="Predict Digit from Image", font=FONT_BTN, bg=BTN_COLOR, fg=BTN_TEXT,
                                     activebackground=FG_COLOR, activeforeground=BG_COLOR, bd=0, relief="ridge",
                                     cursor="hand2", command=self.predict_digit_from_image, state="disabled")
        self.predict_btn.pack(pady=10)

    def train_ann_on_mnist(self):
        """Train a simple ANN on the MNIST digits dataset and show test accuracy."""
        self.train_btn.config(state="disabled")
        self.update()
        # Show waiting message
        wait_win = tk.Toplevel(self)
        wait_win.title("Please Wait")
        wait_win.geometry("300x80")
        wait_win.configure(bg=BG_COLOR)
        wait_win.resizable(False, False)
        wait_label = tk.Label(wait_win, text="Training the ANN model on MNIST...\nPlease wait.", font=FONT_LABEL, fg=FG_COLOR, bg=BG_COLOR)
        wait_label.pack(expand=True, fill="both", pady=20)
        wait_win.grab_set()
        wait_win.update()
        try:
            (x_train, y_train), (x_test, y_test) = mnist.load_data()
            x_train = x_train.reshape(-1, 28*28).astype('float32') / 255.0
            x_test = x_test.reshape(-1, 28*28).astype('float32') / 255.0
            y_train_cat = to_categorical(y_train, 10)
            y_test_cat = to_categorical(y_test, 10)
            model = Sequential([
                Dense(128, activation='relu', input_shape=(784,)),
                Dense(64, activation='relu'),
                Dense(10, activation='softmax')
            ])
            model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
            model.fit(x_train, y_train_cat, epochs=5, batch_size=128, verbose=1, validation_data=(x_test, y_test_cat))
            loss, acc = model.evaluate(x_test, y_test_cat, verbose=0)
            self.ann_model = model
            self.mnist_trained = True
            wait_win.destroy()
            messagebox.showinfo("ANN Training", f"ANN trained on MNIST!\nTest accuracy: {acc:.3f}")
            self.predict_btn.config(state="normal")
        except Exception as e:
            wait_win.destroy()
            messagebox.showerror("ANN Error", f"Error training ANN:\n{e}")
            self.train_btn.config(state="normal")

    def predict_digit_from_image(self):
        """Load an image, preprocess, and predict digit using trained ANN."""
        if not self.mnist_trained or self.ann_model is None:
            messagebox.showerror("ANN Error", "Please train the ANN on MNIST first.")
            return
        file_path = filedialog.askopenfilename(filetypes=[("Image files", "*.png;*.jpg;*.jpeg;*.bmp")], title="Select 28x28 Digit Image")
        if not file_path:
            return
        try:
            img = Image.open(file_path).convert('L').resize((28, 28))
            img_arr = np.array(img).reshape(1, 28*28).astype('float32') / 255.0
            pred = self.ann_model.predict(img_arr)
            digit = np.argmax(pred)
            messagebox.showinfo("Prediction", f"Predicted digit: {digit}")
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Error predicting digit:\n{e}")

# Add ANN MNIST tab to the notebook
ann_frame = ANNMNISTFrame(notebook)
notebook.add(ann_frame, text=" ANN (MNIST) - Neural Network")

# --- Start the Tkinter main event loop ---
root.mainloop() 