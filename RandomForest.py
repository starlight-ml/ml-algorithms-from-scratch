import numpy as np
import DecisionTree

class Classifier:
    
    def __init__(self, trees_count = 50):
        self.trees_count = trees_count

    def find_largest_class(self, arr: np.ndarray):
        # Получает коллекцию, возвращает самый частый элемент
        classes_counter = {}
        for elem in arr:
            if elem in classes_counter:
                classes_counter[elem] += 1
            else:
                classes_counter[elem] = 1
        
        return max(classes_counter.keys(), key=classes_counter.get)

    def bootstrap(self,general_len: int) -> list:
        # Пусть выборки будут 60% от общей
        selection_len = int(general_len * 0.6)

        # Создаём список для хранения выборок
        selections = []

        for T in range(self.trees_count):
            current_selection = []
            for i in range(selection_len):
                current_selection.append(np.random.randint(0, selection_len))
            selections.append(current_selection)
        
        return selections
        

    def fit(self, X : np.ndarray, y : np.ndarray):
        # Получаем случайные подвыборки и создаём список, в котором будем хранить деревья
        selections = self.bootstrap(len(y))
        trees = []
        for i in range(len(selections)):
            # Создаём и обучаем дерево на подвыборке 
            trees.append(DecisionTree.Classifier(max_depth=7,min_IG=0.01,randomize_features=True))
            current_X = X[selections[i]]
            current_y = y[selections[i]]
            trees[i].fit(current_X,current_y)

        self.trees = trees

    def predict(self, X : np.ndarray):
        if not hasattr(self, 'trees'):
            print('Лес не построен, используйте fit() для объекта, прежде чем вызывать predict()')
            return
        
        # Создаём матрицу предсказаний всех деревьев, строки - наблюдения, столбцы деревья
        predicts_matrix = np.zeros(shape=(len(X), self.trees_count))

        # Записываем предикты каждого дерева в матрицу
        for idx,tree in enumerate(self.trees):
            predicts_matrix[:,idx] = tree.predict(X)

        predicts = []
        # Находим общий предикт для каждого наблюдения голосованием большинства
        for i in range(len(predicts_matrix)):
            vote_win = self.find_largest_class(predicts_matrix[i,:])
            predicts.append(vote_win)

        return np.array(predicts)
    
class Regressor():

    def __init__(self, trees_count = 50):
        self.trees_count = trees_count

    def bootstrap(self,general_len: int) -> list:
        # Пусть выборки будут 60% от общей
        selection_len = int(general_len * 0.6)

        # Создаём список для хранения выборок
        selections = []

        for T in range(self.trees_count):
            current_selection = []
            for i in range(selection_len):
                current_selection.append(np.random.randint(0, selection_len))
            selections.append(current_selection)
        
        return selections
    
    def fit(self, X : np.ndarray, y : np.ndarray):
        # Получаем случайные подвыборки и создаём список, в котором будем хранить деревья
        selections = self.bootstrap(len(y))
        trees = []
        for i in range(len(selections)):
            # Создаём и обучаем дерево на подвыборке 
            trees.append(DecisionTree.Regressor(max_depth=7,min_VR=0.01,randomize_features=True))
            current_X = X[selections[i]]
            current_y = y[selections[i]]
            trees[i].fit(current_X,current_y)

        self.trees = trees

    def predict(self, X : np.ndarray):
        if not hasattr(self, 'trees'):
            print('Лес не построен, используйте fit() для объекта, прежде чем вызывать predict()')
            return
        
        # Почему матрица, а не просто складывать результаты внутри вектора и потом делить на количество деревьев?
        # если деревьев много, а значения большие, то значения внутри вектора до деления на кол-во деревьев могут переполниться

        # Создаём матрицу предсказаний всех деревьев, строки - наблюдения, столбцы деревья
        predicts_matrix = np.zeros(shape=(len(X), self.trees_count))

        # Записываем предикты каждого дерева в матрицу
        for idx,tree in enumerate(self.trees):
            predicts_matrix[:,idx] = tree.predict(X)

        y_pred = predicts_matrix.mean(axis = 1)

        return y_pred
