import numpy as np

# Важные выводы. 
# Цикл по уникальным значениям, вместо всех в признаке, для перебора разбиений экономит примерно миллион времени на .fit()


class Classifier:
    # ВОЗМОЖНЫЕ ДОРАБОТКИ
    # 1. Сбор и хранение технической информации, типо количество веток, возможно, полученные в результате fit(), IG, чистота классов 

    def __init__(self,max_depth = 3,min_IG = 0.1, randomize_features = False):  
        self.max_depth = max_depth
        self.min_IG = min_IG
        self.randomize_features = randomize_features
        

    def get_unique_values(self, x: np.ndarray) -> list:
        unique = []
        for i in x:
            if i in unique: continue
            if i not in unique: unique.append(i)
        return unique
    
    def find_largest_class(self, arr: np.ndarray):
        classes_counter = {}
        for elem in arr:
            if elem in classes_counter:
                classes_counter[elem] += 1
            else:
                classes_counter[elem] = 1
        
        return max(classes_counter.keys(), key=classes_counter.get)

    def entropy(self, x:np.ndarray) -> float:
        H = 0
        for unique in self.get_unique_values(x):
            unique_value_count = np.sum(x == unique)
            p = unique_value_count/len(x)
            H -= p * np.log2(p)
        
        return H

    
    def information_gain(self,full_set: np.ndarray, left_group: np.ndarray, right_group: np.ndarray) -> float:
        full_entropy = self.entropy(full_set)
        right_entropy = self.entropy(right_group)
        left_entropy = self.entropy(left_group)
        
        left_weight = len(left_group) / len(full_set)
        right_weight = len(right_group) / len(full_set)
        IG = full_entropy - (right_weight * right_entropy + left_weight * left_entropy)
        return IG


    def split_tree(self,X: np.ndarray, y: np.ndarray, tree_depth = 0):
        if len(y) <= 5 or tree_depth > self.max_depth:  
            return {'type' : 'leaf', 
                    'class' : float(self.find_largest_class(y))}

        # splits {(индекс признака, значение порога) : прирост информации} *порог делит согласно <=
        splits = {}
        #Проходимся по всем признакам
        for feature in self.features: 

            # Формируем матрицу с нулевым столбцом - признаком, первым - целевой переменной
            feature_target_matrix = np.hstack((X[:,feature].reshape(-1,1), y.reshape(-1,1)))
            # Сортируем по возрастанию текущего признака для более удобного разделения на правое и левое подмножества
            feature_target_matrix = feature_target_matrix[np.argsort(feature_target_matrix[:,0])]

            # Находим средние значения между уникальными в признаке, чтобы по ним итерировать разделения
            unique_in_feature = self.get_unique_values(feature_target_matrix[:,0])
            # Смотрим а есть ли вообще разные значения в признаке
            if len(unique_in_feature) > 1:
                thresholdes = []
                for j in range(len(unique_in_feature) - 1):
                    mean_btw_thresholdes = (unique_in_feature[j] + unique_in_feature[j+1]) / 2
                    thresholdes.append(mean_btw_thresholdes)

                for threshold in thresholdes:
                    # Ищем индекс порога
                    threshold_idx = np.where(feature_target_matrix[:,0] > threshold)[0][0]
                    
                    # Разделяем на группы и считаем информационный прирост после разделения
                    left_group = feature_target_matrix[:threshold_idx,1]
                    right_group = feature_target_matrix[threshold_idx:,1]
                    split_IG = self.information_gain(y,left_group,right_group)
                    splits[tuple((feature,threshold))] = split_IG
            else: continue
        
        # Если дерево не смогло разделить данные, то возвращаем лист
        if len(splits) == 0:
            return {'type' : 'leaf', 
                    'class' : float(self.find_largest_class(y))}
        
        # Иначе ищем лучшее разделение - с максимальным IG, best_split: (индекс признака, значение порога)
        best_split = max(splits, key=splits.get)
        best_IG = max(splits.values())
        split_feature = best_split[0]
        split_threshold = best_split[1]

        if best_IG <= self.min_IG: 
            return {'type' : 'leaf', 
                    'class' : float(self.find_largest_class(y))}
        else:         
            # Сортируем матрицу по возрастанию лучшего признака
            Xy = np.hstack((X,y.reshape(-1,1)))
            Xy = Xy[np.argsort(Xy[:,split_feature])]
            # Берём первый найденный элемент в признаке больший порогу, так как делим по <=
            split_idx = np.where(Xy[:,split_feature] > split_threshold)[0][0]
            # Формируем группы для дальшейшего деления дерева
            left_X = Xy[:split_idx,:-1]
            left_y = Xy[:split_idx,-1]
            right_X = Xy[split_idx:,:-1]
            right_y = Xy[split_idx:,-1]

            return {'type' : 'node',
                    'feature_idx': split_feature,
                    'threshold' : split_threshold,
                    'best_IG' : best_IG,
                    'left': self.split_tree(left_X,left_y,tree_depth + 1),
                    'right': self.split_tree(right_X,right_y, tree_depth + 1)}
        
    def tree_pass(self, x: np.ndarray, tree):
        if tree['type'] == 'leaf': return tree['class']
        if tree['type'] == 'node':
            # Сравниваем значение в наблюдении с порогом и проходим в нужную ветвь
            if x[tree['feature_idx']] <= tree['threshold']:
                return self.tree_pass(x, tree['left'])
            else:
                return self.tree_pass(x, tree['right'])


    def fit(self, X: np.ndarray, y: np.ndarray):
        # X,y - матрица признаков (n*m), вектор с целевыми значениями (n)
        # tree - словарь содержащий подсловари, по ключам right и left

        # Если пользователь хочет создать более случайное дерево то отбираем часть признаков
        if self.randomize_features:
            # Выбираем признаки, по которым разделяем дерево
            count_of_features = np.random.randint(1,X.shape[1])
            features = []
            while len(features) < count_of_features:
                current_feature = np.random.choice(range(0,X.shape[1]))
                if current_feature in features: continue
                else: features.append(current_feature)
        # Иначе оставляем все
        else: features = range(X.shape[1])
        self.features = features

        tree = self.split_tree(X,y)
        self.tree = tree

    def predict(self, X: np.ndarray):
        if not hasattr(self, "tree"): 
            print("Дерево не построено, воспользуйтесь DecisionTree.Classificator.fit()")
            return
        # Массив для записи предсказаний для каждого наблюдения
        y_pred = []

        # Для каждого наблюдения определяем метку класса и добавляем в общий список
        for x in X:
            y = self.tree_pass(x, self.tree)
            y_pred.append(y)

        return np.array(y_pred)


class Regressor:
    # ВОЗМОЖНЫЕ ДОРАБОТКИ
    # 1. Сбор и хранение технической информации, типо количество веток, возможно, полученные в результате fit(), конечная дисперсия листьев

    def __init__(self,max_depth = 8,min_VR = 0.1, randomize_features = False):  
        self.max_depth = max_depth
        self.min_VR = min_VR
        self.randomize_features = randomize_features
        
    def get_unique_values(self, x: np.ndarray) -> list:
        unique = []
        for i in x:
            if i in unique: continue
            if i not in unique: unique.append(i)
        return unique
    
    def variance_reduction(self, full_set:np.ndarray, left_group:np.ndarray, right_group:np.ndarray):
        # Считаем снижение дисперсии после разделения
        right_weight = len(right_group) / len(full_set)
        left_weight = len(left_group) / len(full_set) 
        var_red = full_set.std() - (left_weight * left_group.std() + right_weight * right_group.std())

        return var_red

    def split_tree(self,X: np.ndarray, y: np.ndarray, tree_depth = 0):
        if len(y) <= 5 or tree_depth > self.max_depth:  
            return {'type' : 'leaf', 
                    'value' : y.mean()}

        # splits {(индекс признака, значение порога) : снижение дисперсии} *порог делит согласно <=
        splits = {}
        #Проходимся по всем признакам
        for feature in self.features: 

            # Формируем матрицу с нулевым столбцом - признаком, первым - целевой переменной
            feature_target_matrix = np.hstack((X[:,feature].reshape(-1,1), y.reshape(-1,1)))
            # Сортируем по возрастанию текущего признака для более удобного разделения на правое и левое подмножества
            feature_target_matrix = feature_target_matrix[np.argsort(feature_target_matrix[:,0])]

            # Находим средние значения между уникальными в признаке, чтобы по ним итерировать разделения
            unique_in_feature = self.get_unique_values(feature_target_matrix[:,0])
            # Смотрим а есть ли вообще разные значения в признаке
            if len(unique_in_feature) > 1:
                thresholdes = []
                for j in range(len(unique_in_feature) - 1):
                    mean_btw_thresholdes = (unique_in_feature[j] + unique_in_feature[j+1]) / 2
                    thresholdes.append(mean_btw_thresholdes)

                for threshold in thresholdes:
                    # Ищем индекс порога
                    threshold_idx = np.where(feature_target_matrix[:,0] > threshold)[0][0]
                    
                    # Разделяем на группы и считаем снижение дисперсии после разделения
                    left_group = feature_target_matrix[:threshold_idx,1]
                    right_group = feature_target_matrix[threshold_idx:,1]
                    split_VR = self.variance_reduction(y,left_group,right_group)
                    splits[tuple((feature,threshold))] = split_VR
            else: continue
        
        # Если дерево не смогло разделить данные, то возвращаем лист
        if len(splits) == 0:
            return {'type' : 'leaf', 
                    'value' : y.mean()}
        
        # Иначе ищем лучшее разделение - с максимальным VR, best_split: (индекс признака, значение порога)
        best_split = max(splits, key=splits.get)
        best_VR = max(splits.values())
        split_feature = best_split[0]
        split_threshold = best_split[1]

        if best_VR <= self.min_VR: 
            return {'type' : 'leaf', 
                    'value' : y.mean()}
        else:         
            # Сортируем матрицу по возрастанию лучшего признака
            Xy = np.hstack((X,y.reshape(-1,1)))
            Xy = Xy[np.argsort(Xy[:,split_feature])]
            # Берём первый найденный элемент в признаке больший порогу, так как делим по <=
            split_idx = np.where(Xy[:,split_feature] > split_threshold)[0][0]
            # Формируем группы для дальшейшего деления дерева
            left_X = Xy[:split_idx,:-1]
            left_y = Xy[:split_idx,-1]
            right_X = Xy[split_idx:,:-1]
            right_y = Xy[split_idx:,-1]

            return {'type' : 'node',
                    'feature_idx': split_feature,
                    'threshold' : split_threshold,
                    'best_VR' : best_VR,
                    'left': self.split_tree(left_X,left_y,tree_depth + 1),
                    'right': self.split_tree(right_X,right_y, tree_depth + 1)}
        
    def tree_pass(self, x: np.ndarray, tree):
        if tree['type'] == 'leaf': return tree['value']
        if tree['type'] == 'node':
            # Сравниваем значение в наблюдении с порогом и проходим в нужную ветвь
            if x[tree['feature_idx']] <= tree['threshold']:
                return self.tree_pass(x, tree['left'])
            else:
                return self.tree_pass(x, tree['right'])


    def fit(self, X: np.ndarray, y: np.ndarray):
        # X,y - матрица признаков (n*m), вектор с целевыми значениями (n)
        # tree - словарь содержащий подсловари, по ключам right и left

        # Если пользователь хочет создать более случайное дерево то отбираем часть признаков
        if self.randomize_features:
            # Выбираем признаки, по которым разделяем дерево
            count_of_features = np.random.randint(1,X.shape[1])
            features = []
            while len(features) < count_of_features:
                current_feature = np.random.choice(range(0,X.shape[1]))
                if current_feature in features: continue
                else: features.append(current_feature)
        # Иначе оставляем все
        else: features = range(X.shape[1])
        self.features = features

        tree = self.split_tree(X,y)
        self.tree = tree

    def predict(self, X: np.ndarray):
        if not hasattr(self, "tree"): 
            print("Дерево не построено, сначала воспользуйтесь .fit() для этого объекта")
            return
        # Массив для записи предсказаний для каждого наблюдения
        y_pred = []

        # Для каждого наблюдения определяем значение и добавляем в общий список
        for x in X:
            y = self.tree_pass(x, self.tree)
            y_pred.append(y)

        return np.array(y_pred)