# shared_lib_path <- "/work/crss8030/instructor_data/shared_R_libs"

#class_packages <- c("tidymodels", "tidyverse", "vip", "ranger", "finetune", "parsnip", "reticulate", "xgboost", "doParallel", "lme4", "here")

#install.packages(class_packages, lib = shared_lib_path)

# .libPaths(c("/work/crss8030/instructor_data/shared_R_libs", .libPaths()))

#install.packages("xgboost") #new pacakage

library(tidymodels)   # Core framework for modeling (includes recipes, workflows, parsnip, etc.)
library(finetune)     # Additional tuning strategies (e.g., racing, ANOVA-based tuning)
library(vip)          # For plotting variable importance from fitted models
library(xgboost)      # XGBoost implementation in R
library(ranger)       # Fast implementation of Random Forests
library(tidyverse)    # Data wrangling and visualization
library(doParallel)   # For parallel computing (useful during resampling/tuning)
library(lme4)         # The matrix package and other mathmatical computation for xgboost
library(here)         # Gives the absolute path starting from Rproj, works well with different scripts (R, .rmd or .qmd)
library(quarto)       # helps to export the qmd script to R script
#library(caret)       # Other great library for Machine Learning 

here::here()


# read using here package
weather <- read_csv(here("data", "weather_monthsum.csv")) %>%
  # separate site to extract the state abbrevations only
  separate(site, into = c("city", "state"), sep = ",") %>%
  # relocate the separated or newly created colnames 
  relocate(c("city", "state"), .before = "year") %>%
  # remove the unwanted column
  dplyr::select(-city) %>% 
  mutate(year = as.factor(year))
  

set.seed(931735) # Setting seed to get reproducible results 

weather_split <- initial_split(
  weather, 
  prop = .7, # proption of split same as previous codes
  strata = strength_gtex  # Stratify by target variable
  )

weather_split

weather_train <- training(weather_split)  # 70% of data
weather_train #This is your traing data frame

weather_test <- testing(weather_split)    # 30% of data
weather_test

density_plot <- ggplot() +
  geom_density(data = weather_train, 
               aes(x = strength_gtex),
               color = "red") +
  geom_density(data = weather_test, 
               aes(x = strength_gtex),
               color = "blue") 

# lets print the undergoing process in the console, (important when running in the terminal later on)
cat(paste0("Saving...... density plot of train and test data"))

ggsave(plot = density_plot, 
       path = here("output", "png"),
       filename = "density_plot_test_train.png",
       height = 6,
       width = 9,
       dpi = 600)
  

cat("\nCreate recipe for data preprocessing\n")

weather_recipe <- recipe(strength_gtex ~ ., data = weather_train) %>% # Remove identifier columns and months not in growing season
  step_rm(
    matches("Jan|Feb|Mar|Apr|Nov|Dec")  # Remove non-growing season months
  ) %>%
  # updating the role of the 2 columns as ID, so they arenot used as predictors
  
update_role(c(year, state), new_role = "ID")
weather_recipe

# Prep the recipe to estimate any required statistics
weather_prep <- weather_recipe %>% 
  prep()

# Examine preprocessing steps
weather_prep

# helps to see all the available hyperparameter we can tune for a model
show_model_info("boost_tree")
# helps to see all the models that we can run with the package parsnip
get_from_env("models")

xgb_spec <- #Specifying XgBoost as our model type, asking to tune the hyperparameters
  boost_tree(
   # Total number of boosting iterations
    trees = tune(),
         # Maximum depth of each tree
    tree_depth = tune(),
             # Minimum samples required to split a node
    min_n = tune(),
        # Step size shrinkage for each boosting step
    learn_rate = tune()
      ) %>%
        #specify engine 
  set_engine("xgboost") %>%
       # Set to mode
  set_mode("regression")
  
xgb_spec


set.seed(235) #34549
#set.seed elps create same dataset everytime we split dataset

resampling_foldcv <- vfold_cv(weather_train, # Create 10-fold cross-validation resampling object from training data
                              v = 10)

# Create leave one year out cv object from the sampling data
resampling_fold_loyo <- group_vfold_cv(weather_train, group = year)

# Create leave one location out cv object from the sampling data
resampling_fold_loso <- group_vfold_cv(weather_train, group = state)
# cv means cross validation and loso is leave on step out

set.seed(12345)

xgb_grid <- grid_latin_hypercube(
  tree_depth(),
  min_n(),
  learn_rate(),
  trees(),
  size = 20
)

xgb_grid

ggplot(data = xgb_grid,
       aes(x = tree_depth, 
           y = min_n)) +
  geom_point(aes(color = factor(learn_rate),
                 size = trees),
             alpha = .5,
             show.legend = FALSE)

# Detect Cores for Slurm (Cluster - Sapelo2)

# lets look into our current environment to see the available cores
n_cores <- as.numeric(Sys.getenv("SLURM_CPUS_ON_NODE")) 
#this tells computer to check where it is the number of cores available:
#will be na since we're in our local drive

if (is.na(n_cores)) n_cores <- parallel::detectCores() - 1
# above is same as last week all corse minus 1
# Start the Cluster
cl <- makePSOCKcluster(n_cores)

registerDoParallel(cl)

cat(paste0("\nFound and registered ", n_cores, " cores to work with\n"))



set.seed(76544)

# Create the list of CV techniques so we can loop through them-- helpful for working in parallel for more computational power
cv_list <- list(vfol = resampling_foldcv,
                year = resampling_fold_loyo,
                location = resampling_fold_loso
                )

# Create a empty list to store the results from the loop
results <- list()

# Create our loop: always starts with for 

for (i in seq_along(cv_list)) {
  name <- names(cv_list)[i]
  results [[name]] <- tune_race_anova(object = xgb_spec,
                                      preprocessor = weather_recipe,
                                      resamples = cv_list[[i]],
                                      grid = xgb_grid,
                                      control = control_race(save_pred = TRUE, parallel_over = "everything"))
  
}

stopCluster(cl)


library(dplyr)

# Create a dataframe structure from the list obtained after running the loop--results is a list with a different cross validatoin result within each fold : want to collect metrics for best tree to see r^2 and rmse
results_df <-  tibble(method = names(results), diff_cv = results) %>%
  # Collect the metrices for each CV techniques using map function
#use map to look through list and get metrics values: 
  mutate(metrices = map2(diff_cv, method,
                        ~.x %>%
                          collect_metrics() %>%
                          mutate(method = .y, .before = "trees")
                      ))

results_df

# bind all the metrices together so to select the best performing one
# doing results_df$metrics doesn't show which method was best so let's use collect_metrices above 
all_metrices <- do.call(bind_rows, results_df$metrices)

# Automating to pull the best method out of 3 we ran
#after submitting script to sapelo there is no human intervention so everything must be specified to happen: 
#pulling best method based on rmse:


best_method <- all_metrices %>%
  filter(.metric =="rmse") %>%
  slice_min(mean, n = 1) %>%
  pull(method)
  

# Getting the metrice (hyperparameter values of the best performing CV)
best_cv_object <- results_df %>%
  filter(method == best_method) %>%
  pull(diff_cv) %>% 
  first()

best_method
  

# Best RMSE
best_rmse <- best_cv_object %>% 
      select_best(metric = "rmse")%>% 
  mutate(source = "best_rmse")

best_rmse

# Based on greatest R2
best_r2 <- best_cv_object %>% 
  select_best(metric = "rsq")%>% 
  mutate(source = "best_r2")

best_r2

best_rmse %>% 
  bind_rows(best_rmse, 
            best_r2) %>%
  dplyr::select(source, everything())

final_spec <- boost_tree(
  trees = best_r2$trees,           # Number of boosting rounds (trees)
  tree_depth = best_r2$tree_depth, # Maximum depth of each tree
  min_n = best_r2$min_n,           # Minimum number of samples to split a node
  learn_rate = best_r2$learn_rate  # Learning rate (step size shrinkage)
) %>%
  set_engine("xgboost") %>%
  set_mode("regression")

final_spec

set.seed(10)
final_fit <- last_fit(final_spec,
                weather_recipe,
                split = weather_split)

final_fit %>%
  collect_predictions()

test_met <- final_fit %>%
  collect_metrics() %>% 
  mutate(estimate = round(.estimate, 3))

final_spec %>%
  fit(strength_gtex ~ .,
      data = bake(weather_prep, 
                  weather_train)) %>%
  augment(new_data = bake(weather_prep, 
                          weather_train)) %>% 
  rmse(strength_gtex, .pred) %>%
  bind_rows(
    
    
# R2
final_spec %>%
  fit(strength_gtex ~ .,
      data = bake(weather_prep, 
                  weather_train)) %>%
  augment(new_data = bake(weather_prep, 
                          weather_train)) %>% 
  rsq(strength_gtex, .pred))

final_fit %>%
  collect_predictions() %>%
  ggplot(aes(x = strength_gtex,
             y = .pred)) +
  geom_point() +
  geom_abline() +
  geom_smooth(method = "lm") +
  scale_x_continuous(limits = c(20, 40)) +
  scale_y_continuous(limits = c(20, 40)) 

publication_ready <- final_fit %>%
  collect_predictions() %>%
  ggplot(aes(x = strength_gtex,
             y = .pred)) +
  # Changing the shape of the points to 
  geom_point(aes(fill = strength_gtex), shape = 21, alpha = 0.7, show.legend = F) 
  # Using colorblind friendly color scale 
  scale_fill_viridis_c(option = "H") #option H assigns color to highest values
  # Changing the color and linetype of abline
  geom_abline(color = "red", linetype = 2) +
  
  geom_smooth(method = "lm") +
  labs(x = "Observed Strenght (gtex)",
       y = "Predicted Strength (gtex)")+
  # Annotate R-sq and RMSE value in the plot
  annotate("label", x = Inf, y = -Inf,
           label = paste0("R-sq: ", test_met$estimate[[2]], "\nRMSE: ", test_met$estimate[[1]]),
                          hjust = 1, vjust = -0.5)
           
  
  scale_x_continuous(limits = c(20, 40)) +
  scale_y_continuous(limits = c(20, 40)) +
  
  # Changing the theme of the plot


cat(paste0("\nSaving...... publication ready plot for test dataset\n"))

ggsave(plot = publication_ready, 
       path = here("output", "png"),
       filename = "model_perf_test_data.png",
       height = 6,
       width = 9,
       dpi = 600)
  

vip <- final_spec %>%
  fit(strength_gtex ~ .,
         data = bake(weather_prep, weather_train)) %>% #There little change in variable improtance if you use full dataset
    vi() %>%
  mutate(
    Variable = fct_reorder(Variable, 
                           Importance)
  ) %>%
  ggplot(aes(x = Importance, 
             y = Variable,
             fill = Importance)) +
  geom_col() +
  scale_x_continuous(expand = c(0, 0)) +
  labs(y = NULL)+
  theme(panel.background  = element_rect(fill = "gray82"),
        panel.grid = element_blank())

cat(paste0("\nSaving...... publication ready plot for variable importance\n"))

ggsave(plot = vip, 
       path = here("output/png"),
       filename = "vip_test_data.png",
       height = 6,
       width = 9,
       dpi = 600)

#knitr::purl("04-07_sapelo_partial.qmd", output = "sapelo_script.R", documentation = 0)
