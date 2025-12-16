library(tidyverse)
library(tidymodels)
library(vroom)
library(kknn)

train <- vroom('C:\\Users\\cjmsp\\Desktop\\Stat348\\GGG\\data\\train.csv')
test <- vroom('C:\\Users\\cjmsp\\Desktop\\Stat348\\GGG\\data\\test.csv')

length(unique(train$color))
train$color <- as.factor(train$color)
train$type <- as.factor(train$type)



ggplot(data = train, aes(x = color, fill = type)) +
  geom_bar()

ggplot(data = train, aes(x = type, y = bone_length)) +
  geom_boxplot()
ggplot(data = train, aes(x = type, y = rotting_flesh)) +
  geom_boxplot()
ggplot(data = train, aes(x = type, y = hair_length)) +
  geom_boxplot()
ggplot(data = train, aes(x = type, y = has_soul)) +
  geom_boxplot()

plot(density(train$bone_length[train$type == 'Ghost']))
lines(density(train$bone_length[train$type == 'Ghoul']), col = 'blue')
lines(density(train$bone_length[train$type == 'Goblin']), col = 'red')

plot(density(train$rotting_flesh[train$type == 'Ghost']))
lines(density(train$rotting_flesh[train$type == 'Ghoul']), col = 'blue')
lines(density(train$rotting_flesh[train$type == 'Goblin']), col = 'red')

plot(density(train$hair_length[train$type == 'Ghost']))
lines(density(train$hair_length[train$type == 'Ghoul']), col = 'blue')
lines(density(train$hair_length[train$type == 'Goblin']), col = 'red')

plot(density(train$has_soul[train$type == 'Ghost']))
lines(density(train$has_soul[train$type == 'Ghoul']), col = 'blue')
lines(density(train$has_soul[train$type == 'Goblin']), col = 'red')




knn_recipe <- recipe(type ~ ., data = train) %>%
  step_mutate(hairs = hair_length < .465)

knn_model <- nearest_neighbor(neighbors=tune()) %>%
  set_mode('classification') %>%
  set_engine('kknn')

knn_wf <- workflow() %>%
  add_recipe(knn_recipe) %>%
  add_model(knn_model)

tuning_grid <- grid_regular(neighbors(),
                            levels = 5)

folds <- vfold_cv(train, v = 5, repeats = 1)
CV_results <- knn_wf %>%
  tune_grid(resamples = folds,
            grid=tuning_grid,
            metrics = metric_set(roc_auc))
bestTune <- CV_results %>%
  select_best(metric = 'roc_auc')

final_wf <- knn_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data=train)

knn_preds <- final_wf %>%
  predict(new_data=test, type='class')

kaggle_submission1 <- data.frame(
  id = test$id,
  type = knn_preds$.pred_class
)
vroom_write(x=kaggle_submission1, 
            file="C://Users//cjmsp//Desktop//Stat348//GGG//Preds//knn_preds.csv", 
            delim=",")




my_recipe <- recipe(type ~ ., data = train) %>%
  step_mutate(hairs = hair_length > .465) %>%
  step_dummy(color)

rf_mod <- rand_forest(mtry = tune(),
                      min_n=tune(),
                      trees=500) %>%
  set_engine("ranger") %>%
  set_mode("classification")

rf_workflow <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(rf_mod)

tuning_grid <- grid_regular(mtry(range=c(1,11)),
                            min_n(),
                            levels = 4)

folds <- vfold_cv(train, v = 5, repeats = 1)
CV_results <- rf_workflow %>%
  tune_grid(resamples = folds,
            grid=tuning_grid,
            metrics = metric_set(accuracy))
bestTune <- CV_results %>%
  select_best(metric = 'accuracy')

final_wf <- rf_workflow %>%
  finalize_workflow(bestTune) %>%
  fit(data=train)

rf_preds <- final_wf %>%
  predict(new_data=test, type='class')

kaggle_submission2 <- data.frame(
  id = test$id,
  type = rf_preds$.pred_class
)
vroom_write(x=kaggle_submission2, 
            file="C://Users//cjmsp//Desktop//Stat348//GGG//Preds//rf_preds.csv", 
            delim=",")




my_recipe <- recipe(type ~ ., data=train) %>%
  step_lencode_glm(color, outcome = vars(type)) #%>% #target encoding (must be 2-f

svmRadial <- svm_rbf(rbf_sigma=tune(), cost=tune()) %>% # set or tune
  set_mode("classification") %>%
  set_engine("kernlab")

svmRadial_wf <- workflow() %>%
  add_recipe(my_recipe) %>%
  add_model(svmRadial)


grid_of_tuning_params_Radial <- grid_regular(cost(),
folds <- vfold_cv(train, v = 5, repeats = 1)
CV_results_Radial <- svmRadial_wf %>%
  tune_grid(resamples = folds,
            grid = grid_of_tuning_params_Radial,
            metrics = metric_set(roc_auc))
bestTune_Radial <- CV_results_Radial %>%
  select_best(metric = "roc_auc")


final_wf_Radial <- svmRadial_wf %>%
  finalize_workflow(bestTune_Radial) %>%
  fit(data = train)

my.pca.svmRadial.preds <- predict(final_wf_Radial, new_data = test, type = 'class')

kaggle_submission3 <- my.pca.svmRadial.preds %>%
  bind_cols(test) %>%
  mutate(type = .pred_class) %>%
  dplyr::select(id, type)

vroom_write(x=kaggle_submission3, 
            file="C://Users//cjmsp//Desktop//Stat348//GGG//Preds//svm_preds.csv", 
            delim=",")
