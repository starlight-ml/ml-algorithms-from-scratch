import pandas as pd
import numpy as np

def get_clusters_by_k_means(matrix): #Принимаем матрицу (строки - наблюдения, столбцы критерии)
    # создаём список с результатами тестов в формате (k) : [{центроиды: индексы строк принадлежащих им},значение силуэта]
    k_results = {}
    # создаём множество индексов каждой точки
    points_idxs = set(range(len(matrix)))

    # проход в цикле по разным гиперпараметрам k, для получения оптимального WCSS
    # чтобы найти наилучший k в диапазоне от 1 до количества наблюдений / 10

    for k in range (2, 10):
        #                                    #
        # Начальная инициализация центроидов #
        #                                    #
                                       
        # создаём массив вероятностей для каждой точки быть выбранной
        probabilities = [1/len(matrix) for i in range(len(matrix))]
        # создаём множество индексов центроидов
        centers_idxs = set()

        for i in range(k):
            # Выбираем случайный индекс точки для становления центроидом
            current_choice = np.random.choice(a = list(points_idxs), p = probabilities)
            # Добавляем координаты центроида в массив centers, получая их из матрицы по индексу выбранной точки
            centers_idxs.add(current_choice)

            # Вычисляем квадрат расстояния от каждой точки до центроидов и записываем в словарь
            # Формат (индекс точки) : [индекс её центроида, квадрат расстояния до него]
            points_and_her_center_data = {} 

            for point_idx in points_idxs:
                # создаём словарь дистанций от точки до центроида с соответствующим индексом
                distances_to_centers = {}
                # записываем квадраты расстояний point_idx до каждого из центров в словарь
                for center_idx in centers_idxs:
                    distance = np.sum((matrix[point_idx] - matrix[center_idx]) ** 2)
                    distances_to_centers[center_idx] = distance
                # определяем квадрат расстояния до ближайшего центроида
                min_distance = min(distances_to_centers.values())
                # находим индекс ближайшего центроида
                for idx, distance in distances_to_centers.items():
                    if distance == min_distance: 
                        near_center = idx
                        break
                points_and_her_center_data[point_idx] = [near_center, min_distance]
            
            # перерасчитываем вероятности для каждой точки быть выбранной в качестве нового центра
            WCSS = 0
            for point_idx, data_about_center in points_and_her_center_data.items():
                # Пусть вероятность точки быть выбранной пропорциональна квадрату расстояния от неё до её центроида
                probabilities[point_idx] = data_about_center[1]
                # вычисляем общую сумму квадратов для последующего нормирования
                WCSS += data_about_center[1]

            # Нормируем probabilities для суммы вероятностей = 1
            probabilities /= WCSS #type: ignore

        #                                                                  #
        # Формируем группы на основе информации о всех точках и их центрах #
        #                                                                  #
        
        # Создание словаря формата (координаты центра) : (список индексов принадлежащих ему точек)
        groups = {}
        for point_idx, data_about_center in points_and_her_center_data.items():
            # получаем координаты центра исходя из его индекса
            center_pos = tuple(matrix[data_about_center[0]])
            if center_pos in groups:
                groups[center_pos].append(point_idx)
            else:
                groups[center_pos] = [point_idx] 
            

        #                                                            #
        # Создаём возможность начальным центроидам сойтись к средним #
        #                                                            #
        iteration_max = 25
        iteration_count = 0
        epsilon = 0.005
        last_wcss = 0

        # Запускаем цикл сходимости с критерием epsilon и ограничением на количество итераций iteration_max
        while(abs(WCSS - last_wcss) > epsilon and iteration_count < iteration_max):
            last_wcss = WCSS
            WCSS = 0
            # создаём список, где будут храниться новые координаты центров
            new_centers = []
            for points_list in groups.values():
                # Формируем матрицу точек, принадлежащих центроиду
                points_in_group = [matrix[i] for i in points_list]
                points_in_group_matrix = np.array(points_in_group)
                # вычисляем среднее столбцов матрицы для получения координат нового центра
                mean_coords = np.mean(points_in_group_matrix, axis=0)
                # добавляем новый центр в список
                new_centers.append(mean_coords)
            
            # получаем данные о точках и их центрах
            for point_idx in points_idxs:
                # создаём словарь дистанций от точки до центроида с соответствующим индексом
                distances_to_centers = {}
                # записываем квадраты расстояний point_idx до каждого из центров в словарь
                for center in new_centers:
                    distance = np.sum((matrix[point_idx] - center) ** 2)
                    distances_to_centers[tuple(center)] = distance
                # определяем квадрат расстояния до ближайшего центроида
                min_distance = min(distances_to_centers.values())
                # находим индекс ближайшего центроида
                for idx, distance_value in distances_to_centers.items():
                    if distance_value == min_distance: 
                        near_center = idx
                        break
                points_and_her_center_data[point_idx] = [near_center, min_distance]
                WCSS += min_distance
            
            # очищаем groups и формируем новые группы (координаты центра) : (список индексов точек)
            groups = {}
            for point_idx, data_about_center in points_and_her_center_data.items():
                # получаем координаты центра исходя из его индекса
                center_pos = data_about_center[0]
                if center_pos in groups:
                    groups[center_pos].append(point_idx)
                else:
                    groups[center_pos] = [point_idx]
            
            iteration_count += 1

        # Сошедшиеся кластеры записываем в final_groups
        final_groups = groups

        #
        # Вычисляем "силуэт" для текущего k
        #
        all_s_x = []
        
        for x in points_idxs:
            distances_wc = []
            cluster_one_element_tracker = False

            for cluster in final_groups.values():
                if x in cluster:
                    cluster_without_x = [i for i in cluster if i != x]
                    if(len(cluster_without_x) <= 0):
                        cluster_one_element_tracker = True
                        break
                    cluster_points = matrix[cluster_without_x]
                    distances_within = np.linalg.norm(cluster_points - matrix[x], axis = 1)
                    current_a_x = distances_within.mean()
                else:
                    cluster_points = matrix[cluster]
                    current_distances = np.linalg.norm(cluster_points - matrix[x], axis = 1)
                    distances_wc.append(current_distances.mean())
            if(cluster_one_element_tracker):
                current_s_x = 0
            else:
                current_b_x = min(distances_wc)
                current_s_x = (current_b_x - current_a_x)/max(current_a_x,current_b_x)
            all_s_x.append(current_s_x)
        
        silhouette = np.array(all_s_x).mean()
        k_results[k] = [final_groups,silhouette]

    max_s = -1
    max_s_idx = 2 #цикл перебора начинается с k = 2
    for idx, [clusters,silhouette] in k_results.items():
        if silhouette > max_s:
            max_s = silhouette
            max_s_idx = idx

    return k_results[max_s_idx][0]

