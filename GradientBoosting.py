import DecisionTree
import numpy as np

class Regressor:

    def __init__(self, trees_count = 100, learning_rate = 0.1):
        self.trees_count = trees_count
        self.learning_rate = learning_rate

    def fit(self, X:np.ndarray, y:np.ndarray):
        # Создаём базовое предсказание модели с помощью среднего
        default_predict = y.mean()
        # Создаём список для деревьев исправляющих ошибку базового предсказания
        trees = []

        #Последовательно обучаем деревья
        last_predict = np.ones(len(y)) * default_predict

        for i in range(self.trees_count):
            anti_grad = y - last_predict
            # Новое дерево учим предсказывать нужное исправление ошибки
            new_tree = DecisionTree.Regressor()
            new_tree.fit(X, anti_grad)
            last_predict += self.learning_rate * new_tree.predict(X)
            trees.append(new_tree)

        self.default_predict = default_predict
        self.trees = trees

    def predict(self, X: np.ndarray):
        y_pred = self.default_predict

        for tree in self.trees:
            y_pred += tree.predict(X) * self.learning_rate

        return y_pred
    

class Classifier():

    def __init__(self, trees_count = 20, learning_rate = 0.1):
        self.trees_count = trees_count
        self.learning_rate = learning_rate

    def get_unique_values(self, x: np.ndarray) -> list:
        unique = []
        for i in x:
            if i in unique: continue
            if i not in unique: unique.append(i)
        return unique

    def softmax(self, x):
        e_x = np.exp(x-np.max(x,axis=1,keepdims=True))
        return e_x/ np.sum(e_x,axis=1,keepdims=True)

    def fit(self, X: np.ndarray, y: np.ndarray):
        classes = {}
        # Получаем все классы из выборки
        uniques = self.get_unique_values(y)
        # Считаем вероятность быть выбранным для каждого класса
        for value in uniques:
            p = sum(y == value) / len(y)
            classes[value] = p

        # Создаём матрицу с базовым предсказанием (кол-во наблюдений, кол-во классов)
        default_prediction = np.zeros((len(X),len(classes)))
        # Создаём матрицу истинных меток, но формы (кол-во наблюдений, кол-во классов)
        y_matrix = np.zeros((len(X),len(classes)))
        for idx, p in enumerate(classes.values()):
            # Каждый столбец заполняется значением вероятности быть выбранным для соответствующего класса
            default_prediction[:, idx] = np.ones(len(X)) * p
            y_matrix[:, idx] = np.array(y == idx)
        
        # Создаём список деревьев, trees[итерация бустинга][индекс класса]
        # Так как для каждого класса по одному дереву на предсказание ошибки, а не для всех одно дерево сразу
        trees = []

        last_prediction = default_prediction
        for boosting_iteration in range(self.trees_count):
            trees.append([])
            
            # Для каждого столбца предсказания строим своё дерево решений
            for class_idx in range(last_prediction.shape[1]):
                anti_grad =  y_matrix[:, class_idx] - last_prediction[:, class_idx]
                # В задаче классификации используются регрессионные деревья, так как задача предсказания ошибок, а не классов
                new_tree = DecisionTree.Regressor(max_depth=3)
                new_tree.fit(X,anti_grad)
                trees[boosting_iteration].append(new_tree)
                last_prediction[:,class_idx] += new_tree.predict(X) * self.learning_rate
            
            last_prediction = self.softmax(last_prediction)
        
        # Возвращаем строку, как базовое предсказание по классам для наблюдения
        self.default_prediction = default_prediction[0,:]
        self.trees = trees

    def predict(self, X: np.ndarray):
        # Сначала берём базовое предсказание
        y_pred_matrix = np.tile(self.default_prediction,(len(X),1))
        for boosting_iteration in range(len(self.trees)):
            for i in range(y_pred_matrix.shape[1]):
                y_pred_matrix[:,i] += self.trees[boosting_iteration][i].predict(X)
        
        y_pred = np.array([np.argmax(y_pred_matrix[x,:]) for x in range(len(X))])
        return y_pred