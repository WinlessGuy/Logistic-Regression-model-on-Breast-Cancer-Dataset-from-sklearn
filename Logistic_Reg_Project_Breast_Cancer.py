from sklearn.datasets import load_breast_cancer
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import boxcox , yeojohnson


def boxplt(features_df , title):
    plt.figure(figsize= (32,16))
    sns.boxplot(data  = features_df)
    plt.title(title)
    plt.show()


def IQR_outleirs(pd_series , name):
    Q1 = pd_series.quantile(0.25)
    Q3 = pd_series.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outleirs = sum((pd_series < lower_bound) | (pd_series > upper_bound)) # sum use theendo
    print(f"The total outliers of {name} are {outleirs}") 
    plt.figure(figsize= (8,6))
    sns.boxplot(data  = pd_series)
    plt.title(name)
    plt.show()


def outleir_handling(pd_series , lower_limit , upper_limit):
    from scipy.stats.mstats import winsorize
    ser = pd.Series(winsorize(pd_series , limits= (lower_limit , upper_limit)))
    return ser
    


    


def skewness_detection(pd_series , name_of_feature):
    skew_val = pd_series.skew()
    print(f"The skewness of {name_of_feature} is {skew_val}")
    return None


def main():

    cancer = load_breast_cancer()

    df = pd.DataFrame(cancer.data , columns = cancer.feature_names)
    df['Target'] = cancer.target

   # print(df.head(3))

    # Check the shape of the data frame
   # print(f"The shape is {df.shape}")

    # Check for nulls
    nulls = df.isnull().sum()
   # print(f"The total nulls in the df {nulls}")

    #Check for duplicates
    dups = df.duplicated().sum()
   # print(f"The total number of duplicates is {dups}")



    # Checking the outliers
    columns_except_target = df.drop('Target', axis = 1) 
    #boxplt(columns_except_target, "The box plot of the data set")

    # Checking for outliers via IQR in each feature
    # mean radius
    #IQR_outleirs(df['mean radius'] , 'mean radius ')
    df['mean radius'] = outleir_handling(df['mean radius'] , 0 , 0.03)
    #IQR_outleirs(df['mean radius'] , 'mean radius')

    # mean texture
   # IQR_outleirs(df['mean texture'] , 'mean texture')
    df['mean texture'] = outleir_handling(df['mean texture'] , 0 ,0.02)
   # IQR_outleirs(df['mean texture'] , 'mean texture')

    # mean perimeter
    #IQR_outleirs(df['mean perimeter'] , 'perimeter')
    df['mean perimeter'] = outleir_handling(df['mean perimeter'] , 0 , 0.025)
    #IQR_outleirs(df['mean perimeter'] , 'perimeter')

    # mean area
    #IQR_outleirs(df['mean area'], 'area')
    df['mean area'] = outleir_handling(df['mean area'] , 0 ,0.045)
    #IQR_outleirs(df['mean area'], 'area')

    # mean smoothness
    #IQR_outleirs(df['mean smoothness'] , 'smoothness')
    df['mean smoothness'] = outleir_handling(df['mean smoothness'] , 0.01 ,0.045)
    #IQR_outleirs(df['mean smoothness'] , 'smoothness')

    # mean compactness
   # IQR_outleirs(df['mean compactness'] , 'compact')
    df['mean compactness'] = outleir_handling(df['mean compactness'] , 0 , 0.03)
   # IQR_outleirs(df['mean compactness'] , 'compact')

    # mean concavity
    #IQR_outleirs(df['mean concavity'] , 'mean concavity')
    df['mean concavity'] = outleir_handling(df['mean concavity'] , 0,0.04)
   # IQR_outleirs(df['mean concavity'] , 'mean concavity')

   #mean convace points
    #IQR_outleirs(df['mean concave points'] ,'mean concave points')
    df['mean concave points'] = outleir_handling(df['mean concave points'] , 0, 0.018)
    #IQR_outleirs(df['mean concave points'] ,'mean concave points')

    #mean symmetry
    #IQR_outleirs(df['mean symmetry'] , 'mean symmetry')
    df['mean symmetry'] = outleir_handling(df['mean symmetry'] , 0.01 , 0.027)
    #IQR_outleirs(df['mean symmetry'] , 'mean symmetry')        

    # mea nfractal dimension
    #IQR_outleirs(df['mean fractal dimension'] , 'fractal dimension')
    df['mean fractal dimension'] = outleir_handling(df['mean fractal dimension'] , 0,0.027)
    #IQR_outleirs(df['mean fractal dimension'] , 'fractal dimension')

    # radius error
    #IQR_outleirs(df['radius error'] , 'rad error')
    df['radius error'] = outleir_handling(df['radius error'] , 0 , 0.067)
    #IQR_outleirs(df['radius error'] , 'rad error')

    # Texture error
    #IQR_outleirs(df['texture error'] , 'texture error')
    df['texture error'] = outleir_handling(df['texture error'] , 0 , 0.036)
    #IQR_outleirs(df['texture error'] , 'texture error')

    #perimeter error
    #IQR_outleirs(df['perimeter error'] , 'perimeter error')
    df['perimeter error'] = outleir_handling(df['perimeter error'] , 0 , 0.067)
    #IQR_outleirs(df['perimeter error'] , 'perimeter error')

    # area error
    #IQR_outleirs(df['area error'] ,'area error')
    df['area error'] = outleir_handling(df['area error'] , 0,0.12)
    #IQR_outleirs(df['area error'] ,'area error')

    # smoothness error
    #IQR_outleirs(df['smoothness error'] , 'smoothness error')
    df['smoothness error'] = outleir_handling(df['smoothness error'] , 0 , 0.053)
    #IQR_outleirs(df['smoothness error'] , 'smoothness error')

    # compactness error
    #IQR_outleirs(df['compactness error'] , 'compactness error')
    df['compactness error'] = outleir_handling(df['compactness error'], 0 , 0.05)
    #IQR_outleirs(df['compactness error'] , 'compactness error')

    #Concavity error
    #IQR_outleirs(df['concavity error'] , 'concavity error')
    df['concavity error'] = outleir_handling(df['concavity error'] , 0 , 0.04)
    #IQR_outleirs(df['concavity error'] , 'concavity error')

    # conacve points error
    #IQR_outleirs(df['concave points error'] , 'concave pts error')
    df['concave points error'] = outleir_handling(df['concave points error'] , 0, 0.034)
    #IQR_outleirs(df['concave points error'] , 'concave pts error')

    # symmetry error
    #IQR_outleirs(df['symmetry error'] , 'symmetry error')
    df['symmetry error'] = outleir_handling(df['symmetry error'] , 0 , 0.049)
    #IQR_outleirs(df['symmetry error'] , 'symmetry error')

    # total dimension error
    #IQR_outleirs(df['fractal dimension error']  , 'fractal dimension error') 
    df['fractal dimension error'] = outleir_handling(df['fractal dimension error'] , 0 , 0.05)
    #IQR_outleirs(df['fractal dimension error']  , 'fractal dimension error') 

    # worst radius
    #IQR_outleirs(df['worst radius'] , 'wost radius')
    df['worst radius'] = outleir_handling(df['worst radius'] , 0 , 0.03)
    #IQR_outleirs(df['worst radius'] , 'wost radius')

    # worst texture
    #IQR_outleirs(df['worst texture'] , 'worst texture') # 0.008
    df['worst texture'] = outleir_handling(df['worst texture'] , 0 , 0.009)
    #IQR_outleirs(df['worst texture'] , 'worst texture') # 0.008

    # worst perimeter
    #IQR_outleirs(df['worst perimeter'] , 'w perimeter') # 0.026
    df['worst perimeter'] = outleir_handling(df['worst perimeter'] , 0 , 0.027)
    #IQR_outleirs(df['worst perimeter'] , 'w perimeter') # 0.026

    # worst area
    #IQR_outleirs(df['worst area'] , 'w area') # 0.043
    df['worst area'] = outleir_handling(df['worst area'] , 0 , 0.065)
    #IQR_outleirs(df['worst area'] , 'w area') # 0.043

    # worst smoothness
    #IQR_outleirs(df['worst smoothness'] , 'worst smoothness') # 0.012
    df['worst smoothness'] = outleir_handling(df['worst smoothness'] , 0.012 , 0.012)
    #IQR_outleirs(df['worst smoothness'] , 'worst smoothness') # 0.012

    # worst compactness
    #IQR_outleirs(df['worst compactness'] , 'worst compactness')
    df['worst compactness'] = outleir_handling(df['worst compactness'] , 0 , 0.029)
    #IQR_outleirs(df['worst compactness'] , 'worst compactness')

    # worse concavity 
    #IQR_outleirs(df['worst concavity'] , 'w concavity') # 0.021
    df['worst concavity'] = outleir_handling(df['worst concavity'] , 0 , 0.023)
    #IQR_outleirs(df['worst concavity'] , 'w concavity') # 0.021

    # worst concave points
    #IQR_outleirs(df['worst concave points'] , 'worst concave points')
    # no need to fix this one

    # worst symmetry
    #IQR_outleirs(df['worst symmetry'] , 'worst symmetry') # 0.040
    df['worst symmetry'] = outleir_handling(df['worst symmetry'] , 0 , 0.041)
    #IQR_outleirs(df['worst symmetry'] , 'worst symmetry') # 0.040

    # worst fractal dimension
    #IQR_outleirs(df['worst fractal dimension'] , 'wr fractal dim') # 0.042
    df['worst fractal dimension'] = outleir_handling(df['worst fractal dimension'] , 0 , 0.043)
    #IQR_outleirs(df['worst fractal dimension'] , 'wr fractal dim') # 0.042

    



    # now we handle the skewness of every fucking feature
    # must use the fucking loop for it
    for feature_name , feature_vals in df.drop('Target' , axis = 1).items(): # items returns the name and the values 
        
        skewness_detection(feature_vals , feature_name)
        min  = np.min(feature_vals)
        if(min > 0 ):
            df[feature_name] ,lmbda = boxcox(df[feature_name]) 
        else:
            df[feature_name],lmbda = yeojohnson(df[feature_name])
        skewness_detection(df[feature_name] , feature_name)   

    # brother fixed all the skewness and now lets move on to the assumptions
    #     Linearity of assumptions will be checked after scaling the data and making the model

    # Checking for the correlations 
    relations = df.corr(method = 'pearson')
    #print(relations) Shit is way too complex to be checked for every single feature

    
    
    
    # Now splitting the data
    from sklearn.model_selection import train_test_split
    X = df.drop('Target' , axis = 1)
    y = df['Target']

    x_tr , x_ts , y_tr , y_ts = train_test_split(X , y , test_size= 0.2 , random_state= 42)




    #Handling the class imbalance via using the SMOTE method
    from imblearn.over_sampling import SMOTE
    smt = SMOTE(random_state= 42)
    x_tr_res , y_tr_res = smt.fit_resample(x_tr, y_tr)



    # Scale the fucking data mate
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    scaler.fit(x_tr_res)
    x_tr_scaled = scaler.transform(x_tr_res)  # have to convert these into the data frame
    x_ts_scaled = scaler.transform(x_ts) 

    x_tr_sc = pd.DataFrame(x_tr_scaled , columns = x_tr.columns , index = x_tr_res.index)
    x_ts_sc = pd.DataFrame(x_ts_scaled , columns = x_ts.columns , index = x_ts.index)

    #print(x_tr_sc)

    training_data  = pd.concat([x_tr_sc , y_tr] , axis = 1)


    # Build the model
    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(max_iter= 1000)
    
    # Using GridSearch CV to find the best hyper parameters
    from sklearn.model_selection import GridSearchCV
    
    parameter_grid = {
        'C' : [0.1,0.5,0.25,0.75,1,0.001],
        'penalty' : ['l1'],
        'solver' : ['liblinear']
    }

    cdCV = GridSearchCV(
        estimator = model ,
        param_grid= parameter_grid,
        scoring = 'f1',
        cv = 5 , 
        verbose  = 1
    )
    
    cdCV.fit(x_tr_sc , y_tr_res)

    #Now printing the best parameters
    print(f"The best parameters \n{cdCV.best_params_}")
    
    # Now making the best model
    best_model = cdCV.best_estimator_
    
    # The model is already trained mate, we dont train it again here

    y_tr_pred = best_model.predict(x_tr_sc)
    y_ts_pred = best_model.predict(x_ts_sc)


    # Now we evaluate the model performance by using the stratified K Fold
    from sklearn.model_selection import StratifiedKFold , cross_validate
    cv = StratifiedKFold(n_splits= 8)
    scores = cross_validate(best_model , X = x_tr_sc , y = y_tr_res , cv = cv , scoring = ['f1'] , return_train_score= True)

    print(f"The training scores\n {scores['train_f1'].mean()} \nand the testing scores \n {scores['test_f1'].mean()}")

    #



main()