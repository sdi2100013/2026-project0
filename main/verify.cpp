#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include <exception>

#include "args.hpp"
#include "database.hpp"
#include "evaluation.hpp"
#include "exact.hpp"
#include "feature_store.hpp"
#include "hpatches_gt.hpp"
#include "rerank.hpp"
#include "retrieval.hpp"
#include "vocabulary.hpp"

namespace {

using Clock = std::chrono::steady_clock;

//υπολογισμός του χρόνου που έχει περάσει σε milliseconds
double msSince(Clock::time_point start) {
	return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

//τρόποι κατάταξης των υποψηφιων ηκονων
enum Ranking {
	kBefore,
	kAfter,
	kByMatches,
	kRankings
};


//ονόματα των κατατάξεων για την εμφάνιση των αποτελεσμάτων
const char* const kRankingNames[kRankings] = {
	"Before", "After", "ByMatches"
};

//αποθήκευση των αποτελεσμάτων επαλήθευσης και αξιολογησης ενοσ query
struct QueryOutcome {
	//δείκτες των υποψήφιων εικόνων της βάσης από την αρχική ανάκτηση
	std::vector<int> candidates;
	//αποτελεσματα γεωμετρικής επαληθευσης των υποψηφίων
	std::vector<CandidateResult> results;
	//σειρά των υποψηφίων για κάθε τρόπο κατάταξης
	std::vector<int> order[kRankings];
	//μετρικες ανακτησης για κάθε κατάταξη
	QueryMetrics metrics[kRankings];
	//αποτελεσματα αξιολόγησης των εκτιμώμενων ομογραφιών
	HomographyTotals homography;
	//Χρόνοι ανάκτησης και γεωμετρικής επαλήθευσης
	double candidateMs = 0;
	double verifyMs = 0;
};

//μεταφορά των παραμέτρων εκτελεσης στις ριθμισεις του RANSAC
RansacParams ransacParams(const Config& cfg) {
	RansacParams params;
	params.tau = cfg.tau;
	params.maxIterations = cfg.T;
	params.p = cfg.p;
	params.adaptive = cfg.adaptive;
	return params;
}


//επιλογή των πρότων 10 εικόνων της καταταξης για την αξιολόγηση
std::vector<int> top10(const std::vector<int>& order, const std::vector<int>& candidates) {
	std::vector<int> top;
	for (size_t k = 0; k < order.size() &&
	     k < static_cast<size_t>(kTopK); ++k) {
		top.push_back(candidates[order[k]]);
	}
	return top;
}

// Ανάκτηση, γεωμετρική επαλήθευση και αξιολόγηση ενός query
bool processQuery(const Config& cfg, const SearchData& data, int q, const TopC& retrieve, FeatureStore& store,
                  QueryOutcome& out, std::string& error) {
	//δημιουργια του BoVW διανύσματος του συγκεκριμένου query
	Matrix query(1, data.queries.cols);
	for (int j = 0; j < query.cols; ++j) {
		query.row(0)[j] = data.queries.row(q)[j];
	}
	//ανάκτηση των C πρότων υποψήφιων εικόνων και μέτρηση χρόνου
	auto start = Clock::now();
	out.candidates = retrieve(query, cfg.C);
	out.candidateMs = msSince(start);
	//ααποδέσμευση των χαρακτηριστικών του προηγούμενου query από τη μνήμη
	store.clearMemory();
	//φορτωση ή εξαγωγή των SIFT χαρακτηριστικων του query
	const ImageFeatures* queryFeatures = nullptr;
	if (!store.get(queryKey(data.queryIds[q]), queryFeatures, error)) {
		return false;
	}
	//φόρτωση ή εξαγωγή των SIFT χαρακτηριστικών των υποψηφίων
	std::vector<const ImageFeatures*> candidateFeatures;
	candidateFeatures.reserve(out.candidates.size());
	for (int row : out.candidates) {
		ImageKey key;
		const ImageFeatures* features = nullptr;
		if (!keyFromDbId(data.dbIds[row], key, error)) {
			return false;
		}
		if (!store.get(key, features, error)) {
			return false;
		}
		candidateFeatures.push_back(features);
	}
    //προετοιμασια των παραμέτρων του RANSAC
    RansacParams ransac = ransacParams(cfg);
    //εναρξη μετρησης του χρόνου γεωμετρικής επαλιθευσης
    start = Clock::now();
    //Αρχικοποίηση των αποτελεσμάτων για κάθε υποψήφια εικόνα
    out.results.assign(out.candidates.size(), CandidateResult());
    //γεωμετρική επαλήθευση κάθε υποψήφιας εικόνας
    for (size_t i = 0; i < out.candidates.size(); ++i) {
	    std::vector<TwoNearest> nearest;
	    //ευ'ρεση των δύο κοντινότερων descriptors για κάθε descriptor του query
        if (!twoNearest(queryFeatures->descriptors, candidateFeatures[i]->descriptors, nearest, error)) {
		    return false;
        }
	    //καθορισμός seed για το συγκεκριμένο ζεύγος εικόνων
	    ransac.seed = ransacSeed(cfg.seed, q, out.candidates[i]);
        //εφαρμογή Lowe ratio test και εκτίμηση ομογραφίας με RANSAC
	    out.results[i] = verifyCandidate(*queryFeatures, *candidateFeatures[i], nearest, cfg.rho, ransac);
	    //αποθήκευση του δείκτη της υποψήφιας εικόνας στη βάση
	    out.results[i].dbIndex = out.candidates[i];
    }
    //διατείρηση της αρχικής σειράς ανάκτησης
    out.order[kBefore].resize(out.candidates.size());
    for (size_t i = 0; i < out.candidates.size(); ++i) {
	    out.order[kBefore][i] = static_cast<int>(i);
    }
    //επανακατάταξη με βαση τους τελικούς inliers του RANSAC
    out.order[kAfter] = rankByInliers(out.results);
    //επαανακατάταξη με βάση το πλήθος των αποδεκτών matches
    out.order[kByMatches] = rankByMatches(out.results);
    //λήξη μέτρησης του χρόνου γεωμετρικής επαλήθευσης
    out.verifyMs = msSince(start);
    //Αξιολόγηση των μετρικών ανάκτησης για κάθε τρόπο κατάταξης
    for (int r = 0; r < kRankings; ++r) {
	    out.metrics[r] = evaluateQuery(top10(out.order[r], out.candidates), data.relevant[q]);
    }
    //γορτωση των ομογραφιων αναφοράς όλων των σχετικών εικόνων
    std::map<int, Eigen::Matrix3d> groundTruth;
    for (int row : data.relevant[q]) {
	    const std::string path = groundTruthPath(cfg.hp, data.dbIds[row]);
        if (!readGroundTruth(path, groundTruth[row], error)) {
		    return false;
	    }
    }
    //υπολογισμός των συντταγμένων των τεσσάρων γωνιών του query
    const auto corners = imageCorners(queryFeatures->width, queryFeatures->height);
    //Αξιολογηση των εκτιμώμενων ομογραφιών των σχετικών υποψηφίων
    return evaluateQueryHomographies(out.results, groundTruth, corners, out.homography, error);
}

//υπολογισμός των μέσων μετρικών ανάκτησης για έναν τρόπο κατάταξης
QueryMetrics meanMetrics(const std::vector<QueryOutcome>& outcomes, Ranking ranking) {
	QueryMetrics mean;
	for (const QueryOutcome& o : outcomes) {
		mean.recall5 += o.metrics[ranking].recall5 / outcomes.size();
		mean.recall10 += o.metrics[ranking].recall10 / outcomes.size();
		mean.ap10 += o.metrics[ranking].ap10 / outcomes.size();
	}
	return mean;
}


//συγκέντρωση των αποτελεσμάτων αξιολόγησης ομγραφιών όλων των queries
HomographyTotals totalHomographies(const std::vector<QueryOutcome>& outcomes) {
	HomographyTotals total;
	for (const QueryOutcome& o : outcomes) {
		total.merge(o.homography);
	}
	return total;
}


//εγγραφη αριθμητικής τιμής ή NA όταν η τιμή δεν ορίζεται
void writeValue(std::ostream& os, double value) {
	if (std::isnan(value)) {
		os << "NA";
	} else {
		os << value;
	}
}

//εγγραφη των αποτελεσμάτων ενός query στο αρχείο εξόδου
void writeQuery(std::ostream& os, const SearchData& data, int q, const QueryOutcome& o) {
	//αναγνωριστικό του query και πλήθος υποψήφιων εικόνων
	os << "Query: " << data.queryIds[q] << "\n" << "Candidates: " << o.candidates.size() << "\n";
	//εμφάνιση των πρότων 10 εικόνων πριν τη γεωμετρική επαλήθευση
	for (size_t k = 0; k < o.candidates.size() && k < static_cast<size_t>(kTopK); ++k) {
		os << "Before-Rank-" << k + 1 << ": " << data.dbIds[o.candidates[k]] << "\n";
	}
	//εμφάνιση των πρότων 10 εικόνων μετά την επανακατάταξη
	for (size_t k = 0; k < o.order[kAfter].size() && k < static_cast<size_t>(kTopK); ++k) {
		const CandidateResult& result = o.results[o.order[kAfter][k]];
		os << "After-Rank-" << k + 1 << ": " << data.dbIds[result.dbIndex] << "\n" << "After-Inliers-"
           << k + 1 << ": " << result.inliers << "\n" << "After-MedianError-" << k + 1 << ": ";
		writeValue(os, result.medianError);
		os << "\n";
	}
	//εγγραφη των μετρικών ανάκτησης για κάθε τρόπο κατάταξης
	for (int r = 0; r < kRankings; ++r) {
		os << kRankingNames[r] << "-Recall@5: " << o.metrics[r].recall5 << "\n"
		   << kRankingNames[r] << "-Recall@10: " << o.metrics[r].recall10 << "\n"
		   << kRankingNames[r] << "-AP@10: " << o.metrics[r].ap10 << "\n";
	}
	//εγγραφή των αποτελεσμάτων αξιολόγησης των ομογραφιών
	os << "Relevant-In-TopC: " << o.homography.retrieved << "\n" << "Valid-Homographies: " << o.homography.valid << "\n"
	   << "Accurate-Homographies: " << o.homography.accurate << "\n" << "CornerErrorSumPx: " << o.homography.cornerErrorSum << "\n\n";
}

//εγγραφη των αποτελεσμάτων όλων των queries και των συνολικών μετρικών
bool writeResults(const std::string& path, const std::string& title, const SearchData& data,
                  const std::vector<QueryOutcome>& outcomes, std::string& error) {
	//ανοιγμα του αρχειου εξόδου
	std::ofstream out(path);
	if (!out) {
		error = "cannot open '" + path + "' for writing";
		return false;
	}
	//εμφάνιση των δεκαδικών αριθμών με 6 δεκαδικά ψηφία
	out.setf(std::ios::fixed);
	out.precision(6);
	out << title << "\n";
	double candidateMs = 0;
	double verifyMs = 0;
	//Εγγραφή των αποτελεσμάτων κάθε query και υπολογισμός μέσων χρόνων
	for (size_t q = 0; q < outcomes.size(); ++q) {
		writeQuery(out, data, static_cast<int>(q), outcomes[q]);
		candidateMs += outcomes[q].candidateMs / outcomes.size();
		verifyMs += outcomes[q].verifyMs / outcomes.size();
	}
	//εγγραφη των μεσν μετρικων ανακτησης για κάθε κατάταξη
	for (int r = 0; r < kRankings; ++r) {
		const QueryMetrics mean = meanMetrics(outcomes, static_cast<Ranking>(r));
		out << "Mean" << kRankingNames[r] << "Recall@5: " << mean.recall5 << "\n"
		    << "Mean" << kRankingNames[r] << "Recall@10: " << mean.recall10 << "\n"
		    << "Mean" << kRankingNames[r] << "MAP@10: " << mean.ap10 << "\n";
	}
	//εγγραφή των συνολικών μετρικών αξιολόγησης ομογραφιών
	const HomographyTotals total = totalHomographies(outcomes);
	out << "ValidHomographyRate: " << total.validRate() << "\n"
	    << "AccurateHomographyRate5px: " << total.accurateRate() << "\n"
	    << "MeanCornerErrorPx: ";
	writeValue(out, total.meanCornerError());
	//υπολογισμός του πλήθους των αποδεκτών εικόνων MIRFlickr
	const int accepted = data.database.rows - data.hpatchesImages;
	//εγγραφή των στατιστικών της βάσης εικόνων
	out << "\nDatabaseImages: " << data.database.rows << "\n"
	    << "MirflickrExamined: " << accepted + data.skippedDistractors << "\n"
	    << "MirflickrAccepted: " << accepted << "\n"
	    << "MirflickrRejected: " << data.skippedDistractors << "\n";
	//εγγραφή των συνολικών στατιστικών γεωμετρκής επαλήθευσης
	out << "RelevantPairs: " << total.relevantPairs << "\n"
	    << "RelevantInTopC: " << total.retrieved << "\n"
	    << "ValidHomographies: " << total.valid << "\n"
	    << "AccurateHomographies: " << total.accurate << "\n";
	//εγγραφή των μέσων χρόνων εκτέλεσης σε milliseconds
	out << "AverageCandidateTimeMs: " << candidateMs << "\n"
	    << "AverageVerificationTimeMs: " << verifyMs << "\n"
	    << "AverageTotalTimeMs: " << candidateMs + verifyMs << "\n";
	//κλσιμο του αρχείου και έλεγχος επιτυχούς εγγραφής
	out.close();
	if (!out) {
		error = "error while writing '" + path + "'";
		return false;
	}
	return true;
}

//εμφάνιση των συνολικών αποτελεσμάτων του πειράματος στο terminal
void printSummary(const Config& cfg, const std::vector<QueryOutcome>& outcomes) {
	double candidateMs = 0;
	double verifyMs = 0;
	int fewer = 0;
	//θπολογισμός μέσων χρόνων και πλήθους queries με λιγότερους από C υποψηφίους
	for (const QueryOutcome& o : outcomes) {
		candidateMs += o.candidateMs / outcomes.size();
		verifyMs += o.verifyMs / outcomes.size();
		if (static_cast<int>(o.candidates.size()) < cfg.C) {
			++fewer;
		}
	}
	//συγκέντρωση των αποτελεσμάτων αξιολόγησης ομογραφιών
	const HomographyTotals total = totalHomographies(outcomes);
	//εμφάνιση των μέσων μετρικών ανάκτησης για κάθε κατάταξη
	for (int r = 0; r < kRankings; ++r) {
		const QueryMetrics mean = meanMetrics(outcomes, static_cast<Ranking>(r));
		std::cout << kRankingNames[r] << ": Recall@5 " << mean.recall5
		          << ", Recall@10 " << mean.recall10 << ", mAP@10 " << mean.ap10 << "\n";
	}
	//εμφάνιση των συνολικών στατιστικών γεωμετρικής επαλήθευσης
	std::cout << "Relevant pairs: " << total.relevantPairs
	          << ", in Top-C " << total.retrieved
	          << ", valid homographies " << total.valid
	          << ", accurate (< " << kAccurateCornerErrorPx
	          << " px) " << total.accurate << "\n";
	//εμφάνιση των συνολικών μετρικών αξιολόγησης ομογραφιών
	std::cout << "ValidHomographyRate " << total.validRate()
	          << ", AccurateHomographyRate5px " << total.accurateRate()
	          << ", MeanCornerErrorPx " << total.meanCornerError() << "\n";
	//εμφάνιση των μέσων χρόνων εκτέλεσης
	std::cout << "Average time per query: candidates " << candidateMs
	          << " ms, verification " << verifyMs
	          << " ms, total " << candidateMs + verifyMs << " ms\n";
	//εμφάνιση του πλήθους queries που δεν συγκέντρωσαν C υποψηφίους
	std::cout << "Queries with fewer than C=" << cfg.C
	          << " candidates: " << fewer << " of "
	          << outcomes.size() << "\n";
}


} //τελσ nmespace


//main

int main(int argc, char* argv[]) {
	Config cfg;
	std::string error;
	//ανάγνση και έλεγχος των παραμέτρων εκτέλεσης του verify
	if (!parseArgs(std::vector<std::string>(argv + 1, argv + argc), cfg, error, true)) {
		std::cerr << "error: " << error << '\n';
		return 2;
	}
	//χρήση προσορινού αρχείου για την προστασία προηγούμενων αποτελεσμάτων
	const std::string tmpPath = cfg.out + ".tmp";
	std::error_code ec;
	// Έλεγχος δυνατότητας εγγραφής πριν την έναρξη του πειράματος
	if (std::filesystem::is_directory(cfg.out, ec) || !std::ofstream(tmpPath)) {
		std::cerr << "error: cannot write output file '" << cfg.out << "'\n";
		return 1;
	}
	//διαγραφή του προσορινού αρχείου που δημιουργήθηκε για τον έλεγχο
	std::remove(tmpPath.c_str());
    // Προετοιμασία του λεξιλογίου και των BoVW διανυσμάτων της βάσης και των queries
    SearchData data;
    VocabInfo vocab;
    if (!prepareSearchData(cfg, data, vocab, error)) {
	    std::cerr << "error: " << error << '\n';
	    return 1;
    }
    //εμφάνιση πληροοριών για το λεξιλόγιο
    std::cout << "Vocabulary K=" << cfg.vocab << ": "
              << (vocab.fromCache ? "loaded from cache" : "trained and saved")
              << " in " << vocab.seconds << " s\n";
    //εμφάνιση πληροφοριών για τα queries και τις εικόνες της βάσης
    std::cout << "Queries: " << data.queries.rows
              << " (" << cfg.set << "), database: " << data.database.rows
              << " images (" << data.hpatchesImages << " HPatches + "
              << data.database.rows - data.hpatchesImages << " MIRFlickr accepted, "
              << data.skippedDistractors
              << " MIRFlickr rejected without SIFT descriptors)\n";
    //συνάρτηση ανάκτησης των C πρώτων υποψήφιων ηκόνων
    TopC retrieve;
    //τίτλος της μεθόδου ανάκτησης
    std::string title;
    //διαχείριση των αρχικών SIFT χαρακτηριστικών των ηκόνων
    FeatureStore store(cfg.hp, cfg.mir);
    //αποθήκευση των αποτελεσμάτων για κάθε query
    std::vector<QueryOutcome> outcomes(data.queries.rows);
    try {
	    //προετιμασία της επιλεγμένης μεθόδου ανάκτησης
	    if (!makeRetriever(cfg, data, retrieve, title, error)) {
		    std::cerr << "error: " << error << '\n';
		    return 1;
	    }
        //ανάκτηση γεωμετρική επαλήθευση και αξιολόγηση κάθε query
	    for (int q = 0; q < data.queries.rows; ++q) {
		    if (!processQuery(cfg, data, q, retrieve, store, outcomes[q], error)) {
			    std::cerr << "error: query " << data.queryIds[q] << ": " << error << '\n';
			    return 1;
		    }
	    }
    }catch (const std::exception& e) {
	    //διαχήριση εξαιρέσεων κατά την ανάκτηση και επαλήθευση
	    std::cerr << "error: " << e.what() << '\n';
	    return 1;
    }
    //εγραφή των αποτελεσμάτων στο προσωρινό αρχείο
    if (!writeResults(tmpPath, title, data, outcomes, error)) {
	    std::cerr << "error: " << error << '\n';
	    std::remove(tmpPath.c_str());
	    return 1;
    }
    //αντικατάσταση του τελικού αρχείου μετά την επιτιχή εγγραφή
    if (std::rename(tmpPath.c_str(), cfg.out.c_str()) != 0) {
	    std::cerr << "error: cannot replace '" << cfg.out << "'\n";
	    std::remove(tmpPath.c_str());
	    return 1;
    }
    //εμφάνιση των συνολικών αποτελεσμάτων στο terminal
    printSummary(cfg, outcomes);
    std::cout << "Results written to " << cfg.out << "\n";
    return 0;
}