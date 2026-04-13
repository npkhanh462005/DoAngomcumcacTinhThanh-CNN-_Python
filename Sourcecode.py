import tkinter as tk
from tkinter import simpledialog, messagebox
import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist
from scipy.cluster.hierarchy import linkage, dendrogram

class HierarchicalClusteringApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Clustering Demo: K-Means & Hierarchical")
        
        # Dữ liệu chính
        self.points = []        # List chứa tọa độ (x, y) thực tế
        self.point_names = []   # List chứa tên (Tỉnh/Thành phố/Vùng)
        self.point_counter = 1
        
        # Biến cấu hình
        self.distance_metric = tk.StringVar(root)
        self.distance_metric.set("euclidean")
        self.k_value = tk.IntVar(value=6) # Mặc định k=6 (6 vùng kinh tế)

        self.setup_ui()
        self.set_create_point_mode()

    def setup_ui(self):
        # --- 1. Control Panel (Thanh công cụ) ---
        control_frame = tk.Frame(self.root, bd=2, relief=tk.RAISED)
        control_frame.pack(side=tk.TOP, fill=tk.X)
        
        # Nút tạo đỉnh thủ công
        self.btn_create_point = tk.Button(control_frame, text="Tạo đỉnh", command=self.set_create_point_mode, fg='red', bd=3)
        self.btn_create_point.pack(side=tk.LEFT, padx=(10, 5), pady=5)
        
        # Nút tạo đỉnh ngẫu nhiên
        tk.Button(control_frame, text="Random Points", command=self.create_random_points, bd=3).pack(side=tk.LEFT, padx=5, pady=5)

        # Nhập tên file & Đọc dữ liệu
        tk.Label(control_frame, text="File:").pack(side=tk.LEFT, padx=(15, 2))
        self.entry_filename = tk.Entry(control_frame, width=12)
        self.entry_filename.pack(side=tk.LEFT, padx=2)
        self.entry_filename.insert(0, "Dataset.txt")
        tk.Button(control_frame, text="Đọc dữ liệu", command=self.draw_with_dataset, bd=3).pack(side=tk.LEFT, padx=5, pady=5)
        
        # Chọn metric
        metrics = ["euclidean", "cityblock", "minkowski", "correlation"]
        tk.OptionMenu(control_frame, self.distance_metric, *metrics).pack(side=tk.LEFT, padx=5, pady=5)
        
        # Nút Clean
        tk.Button(control_frame, text="Clean", command=self.clear_canvas, fg='blue', bd=3).pack(side=tk.LEFT, padx=10, pady=5)
        
        # Nút Hierarchical cũ
        tk.Button(control_frame, text="HC Only", command=self.show_hierarchical, fg='gray', bd=3).pack(side=tk.LEFT, padx=5, pady=5)

        # --- PHẦN K-MEANS + HC MỚI ---
        # Nhập K
        tk.Label(control_frame, text="| K=").pack(side=tk.LEFT, padx=(10, 2))
        tk.Entry(control_frame, textvariable=self.k_value, width=3).pack(side=tk.LEFT, padx=2)
        
        # Nút chạy chính
        tk.Button(control_frame, text="K-Means + HC", command=self.run_kmeans_and_hierarchical, 
                  fg='white', bg='darkgreen', bd=3, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=5, pady=5)

        # --- 2. Màn hình vẽ (Canvas) ---
        self.canvas = tk.Canvas(self.root, bg="white", height=450, width=700, bd=1, relief=tk.SUNKEN)
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        self.canvas.create_text(350, 225, fill="red", tags="label_text")
        self.canvas.bind("<Configure>", self.recenter_label)

    # ================= XỬ LÝ DỮ LIỆU =================
    def read_coordinates_to_numpy(self, filename='Dataset.txt'):
        data = []
        try:
            with open(filename, 'r', encoding='utf-8') as file:
                for line_num, line in enumerate(file, 1):
                    line = line.strip()
                    if not line or line.startswith('#'): continue
                    
                    # Tách chuỗi
                    parts = line.split()
                    if len(parts) < 3: continue

                    try:
                        x = float(parts[0])
                        y = float(parts[1])
                        
                        # Ghép phần còn lại để xử lý tên
                        remaining = " ".join(parts[2:])
                        
                        # Tách label số ở cuối (nếu có)
                        # Cấu trúc: [Tên Tỉnh] [Label]
                        temp_parts = remaining.rsplit(' ', 1)
                        
                        # Kiểm tra phần tử cuối có phải là số không
                        if len(temp_parts) == 2 and (temp_parts[1].isdigit() or temp_parts[1].lstrip('-').isdigit()):
                            raw_name = temp_parts[0]
                            # label = int(temp_parts[1]) # Ta không dùng label từ file mà dùng K-means để tính lại
                        else:
                            raw_name = remaining
                        
                        # Làm sạch dấu ngoặc kép (Example: """"""Lào Cai"""""" -> Lào Cai)
                        name = raw_name.replace('"', '').strip()
                        
                        data.append((x, y, name))
                    except ValueError:
                        print(f"[Cảnh báo dòng {line_num}] Dữ liệu lỗi: {line}")

        except FileNotFoundError:
            print(f"Không tìm thấy file: {filename}")
            return None

        return data
    
    def draw_with_dataset(self):
        self.clear_canvas()
        filename = self.entry_filename.get().strip()
        if not filename: return
        if not filename.endswith('.txt'): filename += '.txt'

        dataset = self.read_coordinates_to_numpy(filename)
        if not dataset:
            messagebox.showerror("Lỗi", "Không đọc được dữ liệu!")
            return

        R = 3
        # Vẽ lên Canvas (Cần scale tọa độ địa lý sang tọa độ màn hình để dễ nhìn)
        # Giả định tọa độ VN: Long ~102-110, Lat ~8-23
        
        for x, y, name in dataset:
            # Công thức scale ước lượng cho đẹp mắt trên canvas 700x450
            draw_x = (x - 102) * 40 + 50 
            draw_y = (24 - y) * 30 + 30
            
            self.canvas.create_oval(draw_x - R, draw_y - R, draw_x + R, draw_y + R, fill="black", tags="point")
            self.canvas.create_text(draw_x + R + 2, draw_y, text=name, anchor=tk.W, font=("Arial", 8), tags="point_label")
            
            # Lưu dữ liệu gốc để tính toán
            self.points.append((x, y))
            self.point_names.append(name)

        self.point_counter = len(self.points) + 1

    # ================= CÁC HÀM HỖ TRỢ UI =================
    def recenter_label(self, event):
        self.canvas.coords("label_text", event.width / 2, event.height / 2)

    def set_create_point_mode(self):
        self.canvas.bind("<Button-1>", self.create_point_on_click)

    def create_point_on_click(self, event):
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self.points.append((x, y))
        self.point_names.append(str(self.point_counter))
        self.draw_point(x, y, self.point_counter)
        self.point_counter += 1

    def draw_point(self, x, y, index):
        R = 3
        self.canvas.delete("label_text")
        self.canvas.create_oval(x - R, y - R, x + R, y + R, fill="black", tags="point")
        self.canvas.create_text(x + R + 2, y, text=f"({index})", anchor=tk.W, tags="point_label")

    def create_random_points(self):
        self.canvas.unbind("<Button-1>")
        N = simpledialog.askinteger("Input", "Số lượng đỉnh:", parent=self.root, minvalue=1)
        if not N: return
        
        # Tạo random quanh vùng 300,200
        mean = [300, 200]
        cov = [[1500, 0], [0, 1500]]
        pts = np.random.multivariate_normal(mean, cov, N)
        
        for p in pts:
            self.points.append((p[0], p[1]))
            self.point_names.append(str(self.point_counter))
            self.draw_point(p[0], p[1], self.point_counter)
            self.point_counter += 1
        self.set_create_point_mode()

    def clear_canvas(self):
        self.canvas.delete(tk.ALL)
        self.points = []
        self.point_names = []
        self.point_counter = 1
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        self.canvas.create_text(w/2, h/2, fill="red", tags="label_text")

    # ================= LOGIC HIERARCHICAL CŨ (Giữ nguyên) =================
    def show_hierarchical(self):
        if len(self.points) < 2: return
        coords = np.array(self.points)
        metric = self.distance_metric.get()

        if metric == "correlation":
            from scipy.spatial.distance import pdist
            try: Z = linkage(pdist(coords, 'correlation'), 'average')
            except: return
        else:
            Z = linkage(coords, method='single', metric=metric)

        plt.figure(figsize=(10, 5))
        dendrogram(Z, labels=self.point_names, leaf_rotation=90)
        plt.title(f"Hierarchical Clustering ({metric})")
        plt.tight_layout()
        plt.show()

    # ================= LOGIC MỚI: K-MEANS + TÔ MÀU THEO YÊU CẦU =================
    def run_kmeans_and_hierarchical(self):
        # 1. Kiểm tra đầu vào
        if len(self.points) < 2:
            messagebox.showwarning("Cảnh báo", "Không đủ dữ liệu!")
            return
        
        try:
            k = self.k_value.get()
        except:
            messagebox.showerror("Lỗi", "K phải là số nguyên.")
            return

        all_coords = np.array(self.points)
        total_points = len(all_coords)

        # 2. Tách dữ liệu: Data (Tỉnh) và Centroids (Vùng mẫu)
        # Theo yêu cầu: Lấy k điểm cuối cùng làm centroid khởi tạo
        if total_points <= k:
            messagebox.showerror("Lỗi", f"Tổng số điểm ({total_points}) phải lớn hơn K ({k}).")
            return

        split_idx = total_points - k
        
        # Dữ liệu các tỉnh cần gom cụm
        data_points = all_coords[:split_idx]
        data_names = self.point_names[:split_idx]
        
        # Dữ liệu dùng làm centroid ban đầu (Các vùng kinh tế mẫu)
        initial_centroids = all_coords[split_idx:]
        centroid_names = self.point_names[split_idx:] # Tên vùng (VD: Đồng bằng sông Hồng)

        # 3. Chạy K-Means
        final_centroids, labels = self.perform_kmeans(data_points, initial_centroids, k)

        # 4. Chạy Hierarchical (để vẽ dendrogram)
        metric = self.distance_metric.get()
        # Fallback metric nếu correlation lỗi
        linkage_method = 'average' if metric == 'correlation' else 'ward'
        
        try:
            if metric == 'correlation':
                from scipy.spatial.distance import pdist
                Z = linkage(pdist(data_points, 'correlation'), method=linkage_method)
            else:
                Z = linkage(data_points, method=linkage_method, metric=metric)
        except Exception as e:
            Z = linkage(data_points, method='ward', metric='euclidean')

        # 5. Vẽ đồ thị kết hợp
        self.plot_combined(data_points, data_names, labels, Z, final_centroids, centroid_names)

    def perform_kmeans(self, data, initial_centroids, k, max_iter=300):
        centroids = initial_centroids.copy()
        labels = np.zeros(len(data))
        
        for _ in range(max_iter):
            # Tính khoảng cách từ mỗi điểm tới các centroid
            dists = cdist(data, centroids, metric='euclidean')
            
            # Gán nhãn mới
            new_labels = np.argmin(dists, axis=1)
            
            # Nếu không đổi nhãn thì dừng (hội tụ)
            if np.array_equal(labels, new_labels):
                break
            labels = new_labels
            
            # Cập nhật centroid = trung bình cộng các điểm trong cụm
            for i in range(k):
                points_in_cluster = data[labels == i]
                if len(points_in_cluster) > 0:
                    centroids[i] = points_in_cluster.mean(axis=0)
                    
        return centroids, labels

    def plot_combined(self, coords, names, labels, Z, centroids, centroid_names):
        # Tạo bảng màu
        cmap = plt.get_cmap('tab10')
        k = len(centroids)
        colors = [cmap(i % 10) for i in range(k)]
        
        # Chuyển colors sang hex để dùng cho dendrogram
        from matplotlib.colors import to_hex
        leaf_colors_hex = [to_hex(colors[int(l)]) for l in labels]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

        # --- BIỂU ĐỒ 1: SCATTER PLOT (K-MEANS) ---
        unique_labels = sorted(list(set(labels.astype(int))))
        
        for i in unique_labels:
            # Lấy các điểm thuộc cụm i
            cluster_data = coords[labels == i]
            
            # Xác định tên chú thích (Legend)
            # Nếu i nằm trong danh sách tên centroid ban đầu thì lấy tên đó
            if i < len(centroid_names):
                legend_name = centroid_names[i]
            else:
                legend_name = f"Cluster {i}"
            
            # Vẽ các điểm tỉnh
            ax1.scatter(cluster_data[:, 0], cluster_data[:, 1], 
                        c=[colors[i]], s=60, alpha=0.8, label=legend_name)

        # Vẽ tên các tỉnh lên biểu đồ
        for idx, (x, y) in enumerate(coords):
            ax1.annotate(names[idx], (x, y), fontsize=8, alpha=0.7, textcoords="offset points", xytext=(0, 5), ha='center')

        # YÊU CẦU: KHÔNG VẼ DẤU X CỦA CENTROID -> Đã bỏ đoạn ax1.scatter(centroids...)
        
        ax1.set_title("Phân vùng Kinh tế - Xã hội (K-Means)")
        ax1.set_xlabel("Kinh độ")
        ax1.set_ylabel("Vĩ độ")
        ax1.legend(loc='upper right', title="Vùng")
        ax1.grid(True, alpha=0.3)

        # --- BIỂU ĐỒ 2: DENDROGRAM (MÀU THEO K-MEANS) ---
        
        # Hàm xác định màu cho các nhánh nối
        # Logic: Nếu nhánh con nối 2 node cùng màu -> nhánh nối cũng màu đó. Ngược lại -> màu xám.
        link_cols = {}
        n_samples = len(coords)
        
        # Dictionary map index lá -> màu
        leaf_color_map = {i: leaf_colors_hex[i] for i in range(n_samples)}

        for i, (c1, c2, _, _) in enumerate(Z):
            c1, c2 = int(c1), int(c2)
            
            # Lấy màu của con (ưu tiên màu lá, sau đó tới màu nhánh đã lưu)
            col1 = leaf_color_map.get(c1, link_cols.get(c1, 'grey'))
            col2 = leaf_color_map.get(c2, link_cols.get(c2, 'grey'))
            
            if col1 == col2:
                link_cols[n_samples + i] = col1
            else:
                link_cols[n_samples + i] = 'grey'

        def color_func(k):
            return leaf_color_map.get(k, link_cols.get(k, 'grey'))

        dendrogram(
            Z,
            ax=ax2,
            labels=names,
            leaf_rotation=90,
            leaf_font_size=9,
            link_color_func=color_func,
            above_threshold_color='grey'
        )
        
        # Tô màu tên tỉnh ở trục X dendrogram cho khớp cụm
        xtick_labels = ax2.get_xticklabels()
        for lbl in xtick_labels:
            try:
                # Tìm index của tên tỉnh trong danh sách names
                idx = names.index(lbl.get_text())
                lbl.set_color(leaf_colors_hex[idx])
            except: pass

        ax2.set_title("Phân cụm phân cấp (Màu theo vùng K-Means)")
        ax2.set_ylabel("Khoảng cách")
        ax2.set_xlabel("Tỉnh / Thành phố")

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    root = tk.Tk()
    app = HierarchicalClusteringApp(root)
    root.mainloop()
