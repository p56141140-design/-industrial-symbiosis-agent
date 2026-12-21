# 前端（R Shiny）。在專案根目錄建置：docker compose -f deploy/docker-compose.yml build
FROM rocker/r-ver:4.5.3

# 套件版本與本機開發時相同（釘版本；相依套件取映像檔內建的 CRAN 快照）
RUN R -q -e "install.packages('remotes')" \
    && R -q -e "for (p in list(c('jsonlite','2.0.0'), c('htmltools','0.5.9'), c('commonmark','2.0.0'), c('httr2','1.3.0'), c('shiny','1.14.0'), c('bslib','0.11.0'), c('shinychat','0.4.0'))) remotes::install_version(p[1], p[2], upgrade = 'never')" \
    && R -q -e "for (p in c('shiny','bslib','jsonlite','httr2','shinychat','commonmark')) library(p, character.only = TRUE)"

WORKDIR /app
COPY frontend/app.R .
COPY frontend/www www

EXPOSE 3838
CMD ["R", "-q", "-e", "shiny::runApp('app.R', host = '0.0.0.0', port = 3838, launch.browser = FALSE)"]
