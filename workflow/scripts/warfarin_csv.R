# Warfarin PK rows of nlmixr2data::warfarin (the .rda downloaded at a pinned commit; see
# data/warfarin/README.md) -> tidy CSV: one row per dose (evid 1, amt mg) or PK concentration
# (evid 0, dv mg/L), with the covariates (wt kg, age yr, sex).
#   Rscript warfarin_csv.R warfarin.rda out.csv
args <- commandArgs(TRUE)
load(args[1])  # creates `warfarin`
d <- warfarin[warfarin$dvid == "cp", ]
d <- d[order(d$id, d$time, -d$evid), ]
out <- data.frame(id = d$id, time = d$time, amt = d$amt, dv = ifelse(d$evid == 1, NA, d$dv), evid = d$evid,
                  wt = d$wt, age = d$age, sex = as.character(d$sex))
write.csv(out, args[2], row.names = FALSE, quote = FALSE, na = "")
cat(length(unique(out$id)), "subjects,", sum(out$evid == 0), "PK observations,", sum(out$evid == 1), "doses\n")
