
%% WIND POWER FORECASTING USING FIVE REGRESSION MODELS
% Models:
% 1. Linear Regression
% 2. Polynomial Regression
% 3. Ridge Regression
% 4. Lasso Regression
% 5. Elastic Net Regression
%
% Dataset: 1.Xlsx
% Target: Power
% Inputs: Speed, Direction, Time
%
% Evaluation Metrics:
% R2, Adjusted R2, MSE, RMSE, MAE, MAPE, MBE

clc;
clear;
close all;

%% 1. LOAD DATASET

filename = '1';

T = readtable(filename);

% Display dataset information
disp('First five rows of dataset:');
disp(head(T,5));

% Extract columns
rawTime = T.Time;
Speed = T.Speed;
Power = T.Power;
Direction = T.Direction;

%% 2. PROCESS TIME COLUMN

if isdatetime(rawTime)

    Time = rawTime;

elseif isnumeric(rawTime)

    Time = datetime(rawTime,'ConvertFrom','excel');

else

    Time = datetime(string(rawTime), ...
        'InputFormat','M/d/yyyy H:mm');

end

%% 3. DATA PREPROCESSING

% Remove rows containing missing or invalid values

validRows = ~isnat(Time) & ...
            isfinite(Speed) & ...
            isfinite(Power) & ...
            isfinite(Direction);

Time = Time(validRows);
Speed = Speed(validRows);
Power = Power(validRows);
Direction = Direction(validRows);

% Sort data chronologically

[Time,sortIndex] = sort(Time);

Speed = Speed(sortIndex);
Power = Power(sortIndex);
Direction = Direction(sortIndex);

% Convert wind direction into cyclic features

DirectionSin = sind(Direction);
DirectionCos = cosd(Direction);

% Extract time-related features

Hour = hour(Time) + minute(Time)/60;

DayOfYear = day(Time,'dayofyear');

HourSin = sin(2*pi*Hour/24);
HourCos = cos(2*pi*Hour/24);

YearSin = sin(2*pi*DayOfYear/365.25);
YearCos = cos(2*pi*DayOfYear/365.25);

%% 4. CREATE INPUT AND TARGET VARIABLES

X = [Speed, ...
     DirectionSin, ...
     DirectionCos, ...
     HourSin, ...
     HourCos, ...
     YearSin, ...
     YearCos];

% Target variable

Y = Power;

%% 5. SPLIT DATASET INTO TRAINING AND TESTING

% First 80% = Training
% Last 20% = Testing

N = length(Y);

trainSize = floor(0.80*N);

XTrain = X(1:trainSize,:);
YTrain = Y(1:trainSize);

XTest = X(trainSize+1:end,:);
YTest = Y(trainSize+1:end);

TimeTest = Time(trainSize+1:end);

fprintf('\nTotal Samples: %d\n',N);
fprintf('Training Samples: %d\n',length(YTrain));
fprintf('Testing Samples: %d\n',length(YTest));

%% 6. LINEAR REGRESSION

disp('Training Linear Regression...');

LinearModel = fitlm(XTrain,YTrain);

Pred_Linear = predict(LinearModel,XTest);

%% 7. POLYNOMIAL REGRESSION

disp('Training Polynomial Regression...');

% Standardize wind speed using training data only

muSpeed = mean(Speed(1:trainSize));
stdSpeed = std(Speed(1:trainSize));

if stdSpeed == 0
    stdSpeed = 1;
end

SpeedScaled = (Speed-muSpeed)./stdSpeed;

SpeedTrain = SpeedScaled(1:trainSize);
SpeedTest = SpeedScaled(trainSize+1:end);

% Create degree-2 polynomial features

PTrain = [ ...
    SpeedTrain, ...
    SpeedTrain.^2, ...
    DirectionSin(1:trainSize), ...
    DirectionCos(1:trainSize), ...
    HourSin(1:trainSize), ...
    HourCos(1:trainSize), ...
    YearSin(1:trainSize), ...
    YearCos(1:trainSize), ...
    SpeedTrain.*DirectionSin(1:trainSize), ...
    SpeedTrain.*DirectionCos(1:trainSize)];

PTest = [ ...
    SpeedTest, ...
    SpeedTest.^2, ...
    DirectionSin(trainSize+1:end), ...
    DirectionCos(trainSize+1:end), ...
    HourSin(trainSize+1:end), ...
    HourCos(trainSize+1:end), ...
    YearSin(trainSize+1:end), ...
    YearCos(trainSize+1:end), ...
    SpeedTest.*DirectionSin(trainSize+1:end), ...
    SpeedTest.*DirectionCos(trainSize+1:end)];

PolynomialModel = fitlm(PTrain,YTrain);

Pred_Polynomial = predict(PolynomialModel,PTest);

%% 8. RIDGE REGRESSION

disp('Training Ridge Regression...');

% Manually standardize input features

muRidge = mean(XTrain,1);
sigmaRidge = std(XTrain,0,1);

% Prevent division by zero

sigmaRidge(sigmaRidge == 0) = 1;

% Standardize training and testing data

XTrain_Ridge = (XTrain-muRidge)./sigmaRidge;

XTest_Ridge = (XTest-muRidge)./sigmaRidge;

% Train Ridge Regression using L2 regularization

RidgeModel = fitrlinear( ...
    XTrain_Ridge, ...
    YTrain, ...
    'Learner','leastsquares', ...
    'Regularization','ridge', ...
    'Lambda',0.01);

% Generate predictions

Pred_Ridge = predict(RidgeModel,XTest_Ridge);

%% 9. LASSO REGRESSION

disp('Training Lasso Regression...');

% Alpha = 1 represents Lasso regression

[B_Lasso,FitInfo_Lasso] = lasso( ...
    XTrain,YTrain, ...
    'Alpha',1, ...
    'CV',5, ...
    'Standardize',true);

idx_Lasso = FitInfo_Lasso.IndexMinMSE;

Pred_Lasso = XTest*B_Lasso(:,idx_Lasso) + ...
             FitInfo_Lasso.Intercept(idx_Lasso);

%% 10. ELASTIC NET REGRESSION

disp('Training Elastic Net Regression...');

% Alpha = 0.5 combines L1 and L2 regularization

[B_Elastic,FitInfo_Elastic] = lasso( ...
    XTrain,YTrain, ...
    'Alpha',0.5, ...
    'CV',5, ...
    'Standardize',true);

idx_Elastic = FitInfo_Elastic.IndexMinMSE;

Pred_Elastic = XTest*B_Elastic(:,idx_Elastic) + ...
               FitInfo_Elastic.Intercept(idx_Elastic);

%% 11. MODEL EVALUATION

% Combine model predictions

Predictions = [Pred_Linear, ...
               Pred_Polynomial, ...
               Pred_Ridge, ...
               Pred_Lasso, ...
               Pred_Elastic];

ModelNames = { ...
    'Linear Regression'; ...
    'Polynomial Regression'; ...
    'Ridge Regression'; ...
    'Lasso Regression'; ...
    'Elastic Net Regression'};

numModels = size(Predictions,2);

% Initialize metric arrays

R2 = zeros(numModels,1);
AdjustedR2 = zeros(numModels,1);
MSE = zeros(numModels,1);
RMSE = zeros(numModels,1);
MAE = zeros(numModels,1);
MAPE = zeros(numModels,1);
MBE = zeros(numModels,1);  % NEW: Mean Bias Error

n = length(YTest);

% Number of predictors in each model

predictorCounts = [ ...
    size(XTest,2); ...
    size(PTest,2); ...
    size(XTest,2); ...
    size(XTest,2); ...
    size(XTest,2)];

%% 12. CALCULATE ALL EVALUATION METRICS

for i = 1:numModels

    Actual = YTest;
    Predicted = Predictions(:,i);

    % Error calculation

    Errors = Actual-Predicted;

    % Mean Squared Error

    MSE(i) = mean(Errors.^2);

    % Root Mean Squared Error

    RMSE(i) = sqrt(MSE(i));

    % Mean Absolute Error

    MAE(i) = mean(abs(Errors));

    % Mean Absolute Percentage Error

    nonZero = abs(Actual)>eps;

    if any(nonZero)

        MAPE(i) = mean( ...
            abs(Errors(nonZero)./Actual(nonZero)))*100;

    else

        MAPE(i) = NaN;

    end

    % Mean Bias Error (NEW)

    % Positive MBE = Underprediction
    % Negative MBE = Overprediction

    MBE(i) = mean(Actual-Predicted);

    % R-squared

    SSres = sum(Errors.^2);

    SStot = sum((Actual-mean(Actual)).^2);

    if SStot > 0

        R2(i) = 1-SSres/SStot;

    else

        R2(i) = NaN;

    end

    % Adjusted R-squared

    p = predictorCounts(i);

    if n > p+1 && ~isnan(R2(i))

        AdjustedR2(i) = 1- ...
            (1-R2(i))*(n-1)/(n-p-1);

    else

        AdjustedR2(i) = NaN;

    end

end

%% 13. DISPLAY COMPARISON TABLE

Results = table( ...
    ModelNames, ...
    R2, ...
    AdjustedR2, ...
    MSE, ...
    RMSE, ...
    MAE, ...
    MAPE, ...
    MBE);

disp(' ');
disp('========== REGRESSION MODEL COMPARISON ==========');

disp(Results);

% Sort models by RMSE

SortedResults = sortrows(Results,'RMSE','ascend');

disp(' ');
disp('========== MODELS RANKED BY RMSE ==========');

disp(SortedResults);

%% 14. ACTUAL VS PREDICTED POWER GRAPHS

figure('Name','Actual vs Predicted Power');

for i = 1:numModels

    subplot(3,2,i);

    plot(YTest,'b','LineWidth',1.2);

    hold on;

    plot(Predictions(:,i),'r--','LineWidth',1.2);

    xlabel('Testing Samples');
    ylabel('Power (kW)');

    title(ModelNames{i});

    legend('Actual Power','Predicted Power');

    grid on;

end

sgtitle('Actual vs Predicted Wind Power');

%% 15. R-SQUARED COMPARISON

figure('Name','R-Squared Comparison');

bar(R2);

set(gca,'XTick',1:numModels);
set(gca,'XTickLabel',ModelNames);

xtickangle(30);

ylabel('R-Squared');

title('R-Squared Comparison of Regression Models');

grid on;

%% 16. ERROR COMPARISON

figure('Name','Regression Error Comparison');

subplot(1,3,1);

bar(MSE);

set(gca,'XTick',1:numModels);
set(gca,'XTickLabel',ModelNames);

xtickangle(30);

ylabel('MSE');
title('Mean Squared Error');

grid on;

subplot(1,3,2);

bar(RMSE);

set(gca,'XTick',1:numModels);
set(gca,'XTickLabel',ModelNames);

xtickangle(30);

ylabel('RMSE');
title('Root Mean Squared Error');

grid on;

subplot(1,3,3);

bar(MAE);

set(gca,'XTick',1:numModels);
set(gca,'XTickLabel',ModelNames);

xtickangle(30);

ylabel('MAE');
title('Mean Absolute Error');

grid on;

%% 17. MEAN BIAS ERROR COMPARISON (NEW)

figure('Name','Mean Bias Error Comparison');

bar(MBE);

hold on;

yline(0,'k--','LineWidth',1.5);

set(gca,'XTick',1:numModels);
set(gca,'XTickLabel',ModelNames);

xtickangle(30);

ylabel('MBE (kW)');

title('Mean Bias Error Comparison');

grid on;

%% 18. PREDICTION VS ACTUAL SCATTER PLOT

figure('Name','Prediction Scatter Comparison');

for i = 1:numModels

    subplot(3,2,i);

    scatter(YTest,Predictions(:,i),15,'filled');

    hold on;

    minValue = min([YTest;Predictions(:,i)]);
    maxValue = max([YTest;Predictions(:,i)]);

    plot([minValue maxValue], ...
         [minValue maxValue],'k--','LineWidth',1.5);

    xlabel('Actual Power (kW)');
    ylabel('Predicted Power (kW)');

    title(ModelNames{i});

    grid on;

end

sgtitle('Actual Power vs Predicted Power');

%% 19. SAVE RESULTS

% Save comparison table including MBE

writetable(Results, ...
    'Regression_Comparison_Results.csv');

% Save individual predictions

PredictionResults = table( ...
    TimeTest,YTest, ...
    Pred_Linear, ...
    Pred_Polynomial, ...
    Pred_Ridge, ...
    Pred_Lasso, ...
    Pred_Elastic, ...
    'VariableNames',{ ...
    'Time','Actual_Power', ...
    'Linear_Prediction', ...
    'Polynomial_Prediction', ...
    'Ridge_Prediction', ...
    'Lasso_Prediction', ...
    'ElasticNet_Prediction'});

writetable(PredictionResults, ...
    'Wind_Power_Predictions.csv');

%% 20. FINAL OUTPUT

disp(' ');
disp('============================================');

disp('ALL FIVE MODELS TRAINED SUCCESSFULLY!');

disp('============================================');

disp('Linear Regression: Completed');
disp('Polynomial Regression: Completed');
disp('Ridge Regression: Completed');
disp('Lasso Regression: Completed');
disp('Elastic Net Regression: Completed');

disp(' ');
disp('Evaluation metrics include MBE.');

disp('Comparison results saved.');
disp('Predictions saved.');

disp('============================================');
