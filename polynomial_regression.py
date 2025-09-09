import numpy as np

def factorial(x):
    if x == 0 or x == 1: return 1
    return x * factorial(x - 1)

def standart(series):
    return (series - series.mean())/series.std()

def ridge_regularization(X,Y,folds_count,alpha):
    observations_count = len(X)
    folds_indexes = {i * observations_count//folds_count : (i + 1) * observations_count//folds_count for i in range(folds_count - 1)}
    folds_indexes[folds_count - 1] = observations_count
    weigts_sum = 0
    I = np.eye(X.shape[1])
    I[0,0] = 0
    WTSSE = 0

    for start, end in folds_indexes.items():
        train_x = np.zeros((observations_count - (end - start),X.shape[1]))
        train_y = np.zeros((observations_count - (end - start)))
        test_x = X[start:end]
        test_y = Y[start:end]

        current_idx = 0
        for i in range(len(X)):
            if i >= start and i < end: continue
            train_x[current_idx] = X[i]
            train_y[current_idx] = Y[i]
            current_idx += 1
        
        B = np.linalg.solve(np.dot(train_x.T, train_x) + (alpha * I), np.dot(train_x.T, train_y))
        SSE = sum((np.dot(test_x,B) - test_y)**2)
        weigt = observations_count - (end - start)
        weigts_sum += weigt
        WTSSE += SSE * weigt
    WTSSE /= weigts_sum
    return WTSSE

    
def learn(X,Y):
    #начинаем с ridge-регуляризации
    folds_count = 5
    alpha_results = {}

    for alpha in [0.00001,0.0001,0.001,0.01,0.1,1,10,100,1000,10000,100000,1000000]:
        error = ridge_regularization(X,Y,folds_count,alpha)
        alpha_results[alpha] = error
    
    best_result = min(alpha_results.values())

    for alpha, result in alpha_results.items():
        if result == best_result:
            I = np.eye(X.shape[1])
            I[0,0] = 0
            B = np.dot(np.dot(np.linalg.inv(np.dot(X.T,X) + alpha * I),X.T),Y)
            return B

def polynomial_regression(data_frame, predicted_value ,value_types, logic_types, degree):
    #Добавление полиномиальных признаков
    true_signs_idx = len(value_types)
    for i in range(true_signs_idx - 1):
        for j in range(i,true_signs_idx):
            sign_name = value_types[i] + "*" + value_types[j]
            data_frame[sign_name] = data_frame[value_types[i]] * data_frame[value_types[j]]
            value_types.append(sign_name)
    for i in range(2,degree):
        for j in range(true_signs_idx):
            sign_name = value_types[j] + "**" + str(i)
            data_frame[sign_name] = data_frame[value_types[j]] ** i
            value_types.append(sign_name)


    #создание образа матрицы данных
    observation_count = len(data_frame)
    intercept = 1
    signs_count = intercept + len(value_types) + sum([len(data_frame[i].unique()) for i in logic_types])
    X = np.zeros((observation_count, signs_count))
    
    #добавление столбца единиц(интерсепт)
    current_col = 0
    X[:,current_col] = 1
    current_col += 1

    #добавление полиномиальных признаков в матрицу и их стандартизация
    for i in value_types:
        X[:,current_col] = standart(data_frame[i])
        current_col += 1

    #кодирование logic_types с помощью one-hot encoding
    for i in logic_types:
        unique_values = data_frame[i].unique()
        sign_idxs = {unique_values[k] : current_col + k for k in range(len(unique_values))}
        current_col += len(unique_values)

        for idx, row in data_frame.iterrows():
            X[idx, sign_idxs[row[i]]] = 1
    
    #разделение данных на обучение и тест
    border = round(len(X) * 0.9)
    train_x = X[:border]
    test_x = X[border:]
    train_y = data_frame[predicted_value][:border]
    test_y = data_frame[predicted_value][border:]

    #поиск наилучших коэффициентов "B" методом наименьших квадратов с применением кросс-валидации и регуляризации
    B = learn(train_x,train_y)

    #вывод метрик
    predicted_y = np.dot(test_x,B) # type: ignore
    mean = round(test_y.mean(),2)
    MAE = round(abs(test_y - predicted_y).mean(),2)
    RMSE = round(pow(((test_y - predicted_y)**2).mean(),1/2),2)
    print("Mean: " + str(mean))
    print("MAE: " + str(MAE))
    print("RMSE: " + str(RMSE))

