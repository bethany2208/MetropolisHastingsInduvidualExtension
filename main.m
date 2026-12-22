%% Notes
% time is y
% year is x
% beta ~ Normal(0, 100*I)
% error ~ Normal(0, sigma2)
% Standardised time = beta0 + beta1 * standardised competition year + error

%% Importing Data Set + Data Preparation
filename = 'british_200m_freestyle.csv';
Table = readtable(filename);
columnsNeeded = {'time_seconds','date'};
%validating data needed
for k =1:numel(columnsNeeded)
    if ~ismember(columnsNeeded{k}, Table.Properties.VariableNames)
        error("Missing column: %s", columnsNeeded{k});
    end
end
%time in Seconds
timeAll = double(Table.time_seconds);
%Standardise Competition Year
dateColumn = Table.date;
yearAll = nan(height(Table), 1);

if isdatetime(dateColumn)
    yearAll = year(dateColumn);
elseif isnumeric(dateColumn)
    yearAll = dateColumn;
else
    dateText = string(dateColumn);
    for i = 1:height(Table)
        if ismissing(dateColumn(i)) || strlength(dateColumn(i)) == 0
            continue;
        end
        match = regexp(char(dateColumn(i)), '(19|20)\d{2}', 'match', 'once');
        if ~isempty(match)
            yearAll(i) = str2double(match);
        end
    end
end

%Remove any invalid data
valid = isfinite(timeAll) & isfinite(yearAll) & timeAll > 0;
time = timeAll(valid);
competitionYear = yearAll(valid);

fprintf('Usable British records: %d of %d\n', numel(time), height(Table));

%% Sort data and create a Test/Train split
[competitionYear, order] = sort(competitionYear);
time = time(order);

n =numel(time);
trainSize = floor(0.8*n);

Xyear = competitionYear(:);
XtrainYear = Xyear(1:trainSize);
timeTrain = time(1:trainSize);

XtestYear = Xyear(trainSize+1:end);
timeTest = time(trainSize+1:end);

%% Standardise predictor and outcome (only use training data)
xMean = mean(XtrainYear);
xSD = std(XtrainYear);

yMean = mean(timeTrain);
ySD = std(timeTrain);

if xSD == 0 || ySD == 0
    error('The training data do not have enough variation to fit this model.');
end


Xtrain = (XtrainYear - xMean) / xSD;
Xtest = (XtestYear - xMean) / xSD;

yTrainZ = (timeTrain - yMean)/ySD;
Xtrain = [ones(numel(Xtrain), 1), Xtrain];
Xtest = [ones(numel(Xtest), 1), Xtest];

%% Setting Up Bayesian Prior and estimate the common error variance

m0 = [0;0];
v0 = 100 * eye(2);

betaOLS = Xtrain \ yTrainZ;
residualsOLS = yTrainZ - Xtrain * betaOLS;
sigma2 = sum(residualsOLS.^2) / (numel(yTrainZ) -size(Xtrain, 2));

%% Bayesian Linear Regression Model
Vn = inv(inv(v0) + (Xtrain' * Xtrain)/ sigma2)
mun = Vn*(inv(v0) * m0 + (Xtrain' * yTrainZ) / sigma2);
betaAnalytical = mun;
yPredAnalyticalZ = Xtest * betaAnalytical;
yPredAnalytical = yPredAnalyticalZ *ySD + yMean;
%% Model 2: Bayesian Regression using Metropolis-Hastings

iterations = 20000;
burnin = 5000;

beta_current = [0;0];

logPosterior = @(beta) ...
    -0.5*(beta-m0)'*(v0\(beta-m0)) ...
    -0.5/sigma2*sum((yTrainZ-Xtrain*beta).^2);

current_logpost = logPosterior(beta_current);

samples = zeros(iterations,2);

proposalSD = 0.15;

accepted = 0;

for i = 1:iterations

    [beta_new, logpost_new, wasAccepted] = MH_iteration( ...
        beta_current, current_logpost, ...
        Xtrain, yTrainZ, m0, v0, sigma2, proposalSD);

    accepted = accepted + wasAccepted;

    beta_current = beta_new;
    current_logpost = logpost_new;

    samples(i,:) = beta_current';

end

samples = samples(burnin+1:end,:);
beta_MH = mean(samples,1)';
yPredMHZ = Xtest * beta_MH;
yPredMH = yPredMHZ * ySD + yMean;
acceptanceRate = accepted/iterations;

%% 7. Compare predictive accuracy on the same test observations

RMSE_Analytical = sqrt(mean((timeTest - yPredAnalytical).^2));
MAE_Analytical = mean(abs(timeTest - yPredAnalytical));
R2_Analytical = 1 - sum((timeTest - yPredAnalytical).^2) / ...
    sum((timeTest - mean(timeTest)).^2);

RMSE_MH = sqrt(mean((timeTest - yPredMH).^2));
MAE_MH = mean(abs(timeTest - yPredMH));
R2_MH = 1 - sum((timeTest - yPredMH).^2) / ...
    sum((timeTest - mean(timeTest)).^2);

Results = table( ...
    [RMSE_Analytical; RMSE_MH], ...
    [MAE_Analytical; MAE_MH], ...
    [R2_Analytical; R2_MH], ...
    'VariableNames', {'RMSE_seconds', 'MAE_seconds', 'R_squared'}, ...
    'RowNames', {'Analytical_Bayesian', 'Metropolis_Hastings'});

disp(' ');
disp('PREDICTIVE ACCURACY ON THE HELD-OUT TEST DATA');
disp(Results);

fprintf('MH acceptance rate: %.1f%%\n', 100 * acceptanceRate);

%% Comparing Coefficients

%% 9. Plot actual test results and model predictions

figure('Name', 'British 200m Freestyle: prediction comparison');

plot(XtestYear, timeTest, 'ko', 'MarkerFaceColor', 'k', ...
    'DisplayName', 'Actual test times');
hold on;

[yearsPlot, plotOrder] = sort(XtestYear);

analyticalPlot = yPredAnalytical(plotOrder);
mhPlot = yPredMH(plotOrder);

plot(yearsPlot, analyticalPlot, 'b-', 'LineWidth', 2, ...
    'DisplayName', 'Analytical Bayesian');
plot(yearsPlot, mhPlot, 'r--', 'LineWidth', 2, ...
    'DisplayName', 'Bayesian with MH');

xlabel('Competition year');
ylabel('200m freestyle time (seconds)');
title('British Women 200m Freestyle: held-out predictions');
legend('Location', 'best');
grid on;
hold off;

